"""The MCP server drives the real window: `python main.py --mcp` under a
display, over stdio. Run with `python -m pytest tests`."""
import base64
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import h5py
import numpy as np
import pytest
import tifffile
from mcp import Client, StdioServerParameters

REPO = Path(__file__).resolve().parent.parent
SIZE = 64
ENERGIES = np.linspace(7700, 7740, 21)

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(
        sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
        reason="the GUI needs a display",
    ),
]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def scan(tmp_path):
    """A scan as the beamline writes it: sample_proj and sample_back, one
    image per energy, an absorbing blob whose edge shifts toward its centre."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    blob = np.exp(-((yy - 32) ** 2 + (xx - 30) ** 2) / 200.0)
    for kind in ("proj", "back"):
        (tmp_path / f"sample_{kind}").mkdir()
    for e in ENERGIES:
        mu = (0.2 + 1 / (1 + np.exp(-(e - 7718 - 2 * blob))) + 0.8 * np.exp(-((e - 7722 - 2 * blob) ** 2) / 18)) * blob
        back = np.full((SIZE, SIZE), 1000.0, np.float32)
        tifffile.imwrite(tmp_path / "sample_proj" / f"{e:.2f}_eV_proj_0001.tif", (back * np.exp(-mu)).astype(np.float32))
        tifffile.imwrite(tmp_path / "sample_back" / f"{e:.2f}_eV_back_0001.tif", back)
    return tmp_path


class Refusal(Exception):
    pass


@asynccontextmanager
async def window(cwd):
    """`call(tool, **args)` on a TXM-Pal started in `cwd`: the tool's
    structured result, Refusal for a tool error."""
    server = StdioServerParameters(
        command=sys.executable, args=[str(REPO / "main.py"), "--mcp"], cwd=str(cwd), env=dict(os.environ)
    )
    async with Client(server) as c:

        async def call(tool, **args):
            r = await c.call_tool(tool, args)
            if r.is_error:
                raise Refusal(r.content[0].text)
            out = r.structured_content
            call.content = r.content
            return out["result"] if set(out) == {"result"} else out

        call.client = c
        yield call


async def agree(call):
    state = await call("gui_state")
    (dialog,) = state["windows"]
    assert state["state"] == "dialog" and "cite" in dialog["text"]
    assert dialog["buttons"] == ["AgreementDialog/Agree", "AgreementDialog/Disagree"]
    assert (await call("gui_click", id="AgreementDialog/Agree"))["state"] == "idle"


async def load(call, scan):
    """The scan chosen in the Select Path dialog and loaded."""
    r = await call("gui_click", id="pushButtonSelectPath")
    assert r["state"] == "dialog" and r["windows"][0]["file_dialog"]["selects"] == "directory"
    assert (await call("gui_file_dialog", path=str(scan / "sample_proj")))["state"] == "idle"
    r = await call("gui_click", id="pushButtonLoad")
    assert r["state"] == "idle" and r["errors"] == [] and r["log"][-1].endswith("loading done")


async def test_the_tools_are_the_gui_ones(tmp_path):
    async with window(tmp_path) as call:
        names = {t.name for t in (await call.client.list_tools()).tools}
    assert names == {
        "gui_state",
        "gui_controls",
        "gui_get",
        "gui_set",
        "gui_click",
        "gui_wait",
        "gui_file_dialog",
        "gui_mouse",
        "gui_key",
        "gui_screenshot",
        "gui_plot",
        "gui_log",
    }


async def test_disagreeing_ends_the_app(tmp_path):
    async with window(tmp_path) as call:
        await call("gui_state")
        with pytest.raises(Exception):
            await call("gui_click", id="AgreementDialog/Disagree")
            await call("gui_state")


async def test_a_scan_is_analysed_by_clicks_alone(scan):
    async with window(scan) as call:
        await agree(call)
        await load(call, scan)
        assert (await call("gui_get", id="lineEditFilePath"))["value"] == str(scan / "sample_proj")
        (image,) = (await call("gui_plot", id="widgetImageStack/Plot2D"))["images"]
        assert image["shape"] == [SIZE, SIZE]

        # Crop to the ROI typed into the spin boxes.
        assert (await call("gui_set", id="checkBoxROI", value=True))["control"]["value"] is True
        for name, v in (("spinBoxXStart", 4), ("spinBoxXStop", 60), ("spinBoxYStart", 6), ("spinBoxYStop", 58)):
            assert (await call("gui_set", id=name, value=v))["control"]["value"] == v
        await call("gui_click", id="pushButtonROIUpdate")
        roi = next(r for r in (await call("gui_plot", id="widgetImageStack/Plot2D"))["rois"] if r["name"] == "ROI")
        assert (roi["origin"], roi["size"]) == ([4, 6], [56, 52])
        assert (await call("gui_click", id="pushButtonCrop"))["log"][-1].endswith("Image cropped")
        (image,) = (await call("gui_plot", id="widgetImageStack/Plot2D"))["images"]
        assert image["shape"] == [52, 56]

        # Align: its work ends in a message box, which is answered.
        r = await call("gui_click", id="pushButtonAlign")
        assert r["state"] == "dialog" and r["windows"][0]["text"] == "Alignment finished"
        assert (await call("gui_click", id=r["windows"][0]["buttons"][0]))["state"] == "idle"
        shift = (await call("gui_plot", id="widgetPlotShift"))["curves"][0]
        assert shift["legend"] == "shift_abs" and shift["points"] == len(ENERGIES)

        # A hidden panel's button is refused until its panel is shown.
        with pytest.raises(Refusal, match="pushButtonThickness is not shown"):
            await call("gui_click", id="pushButtonThickness")
        await call("gui_click", id="MainWindow/Fitting")
        for name in ("spinBoxNumPreEdge", "spinBoxNumPostEdge"):
            await call("gui_set", id=name, value=3)
        assert (await call("gui_click", id="pushButtonThickness"))["log"][-1].endswith("thickness... done")
        await call("gui_set", id="comboBoxFitModel", value="Gaussian")
        await call("gui_set", id="spinBoxFitPoints", value=11)
        r = await call("gui_click", id="pushButtonFitting")
        assert r["errors"] == [] and r["log"][-1].endswith("peak fitting... done")
        peak = next(i for i in (await call("gui_plot", id="widgetImageStack/Plot2D"))["images"] if i.get("active"))
        assert 7715 < peak["mean"] < 7730

        await call("gui_set", id="doubleSpinBoxRefEnergy", value=7722.0)
        await call("gui_set", id="doubleSpinBoxEnergyRange", value=5.0)
        await call("gui_click", id="pushButtonHistogram")
        (hist,) = (await call("gui_plot", id="widgetPlotHistogram"))["histograms"]
        assert len(hist["edges"]) == len(hist["values"]) + 1 and max(hist["values"]) > 0

        await call("gui_set", id="doubleSpinBoxStartE", value=7720.0)
        await call("gui_set", id="doubleSpinBoxStopE", value=7724.0)
        assert (await call("gui_click", id="pushButtonConcentration"))["log"][-1].endswith("concentration... done")

        r = await call("gui_click", id="pushButtonSaving")
        saved = scan / "sample_result_0.h5"
        assert r["log"][-1].endswith(f"Result saved to {saved}")
        with h5py.File(saved) as f:
            assert f["entry_1/absorbance"].shape == (len(ENERGIES), 52, 56)
            assert f["entry_1/peak"].shape == (52, 56)


async def test_a_roi_drawn_with_the_mouse_gives_its_spectrum(scan):
    async with window(scan) as call:
        await agree(call)
        await load(call, scan)
        await call("gui_click", id="MainWindow/Spectrum Viewer")
        await call("gui_click", id="widgetRoiTableContainer/Add rectangle ROI")
        r = await call("gui_mouse", id="widgetImageStack/Plot2D", action="drag", points=[[20, 22], [40, 42]])
        assert r["errors"] == []
        drawn = [r for r in (await call("gui_plot", id="widgetImageStack/Plot2D"))["rois"] if r["name"] == "ROI 1"]
        assert len(drawn) == 1 and drawn[0]["type"] == "RectangleROI"
        assert np.allclose(drawn[0]["origin"], [20, 22], atol=1) and np.allclose(drawn[0]["size"], [20, 20], atol=1)
        (curve,) = (await call("gui_plot", id="widgetPlotSpectrum"))["curves"]
        assert curve["legend"] == "ROI 1" and curve["x"] == pytest.approx(list(ENERGIES))
        assert curve["y"][-1] > curve["y"][0]  # absorbance rises across the edge
        table = await call("gui_get", id="widgetRoiTableContainer/RegionOfInterestTableWidget")
        assert table["rows"][0][0] == "ROI 1"

        await call("gui_click", id="widgetRoiTableContainer/Delete all ROIs")
        assert (await call("gui_plot", id="widgetPlotSpectrum"))["curves"] == []


async def test_an_image_is_saved_through_the_save_dialog(scan):
    async with window(scan) as call:
        await agree(call)
        await load(call, scan)
        save = next(
            c["id"] for c in await call("gui_controls", under="widgetImageStack", match="Save as") if "enabled" not in c
        )
        r = await call("gui_click", id=save)
        chooser = r["windows"][0]["file_dialog"]
        assert r["state"] == "dialog" and chooser["save"]
        tiff = next(f for f in chooser["name_filters"] if "tif" in f.lower())
        out = scan / "frame.tif"
        assert (await call("gui_file_dialog", path=str(out), name_filter=tiff))["state"] == "idle"
        assert tifffile.imread(out).shape == (SIZE, SIZE)

        # Saving over it asks first.
        await call("gui_click", id=save)
        r = await call("gui_file_dialog", path=str(out), name_filter=tiff)
        ask = next(w for w in r["windows"] if "already exists" in w.get("text", ""))
        assert r["state"] == "dialog"
        r = await call("gui_click", id=next(b for b in ask["buttons"] if b.endswith("/No")))
        assert [w["class"] for w in r["windows"]] == ["QFileDialog"]  # back in the chooser


async def test_what_the_user_cannot_do_is_refused(scan):
    async with window(scan) as call:
        await agree(call)
        with pytest.raises(Refusal, match="spinBoxXStart takes 0 to 3000"):
            await call("gui_set", id="spinBoxXStart", value=5000)
        with pytest.raises(Refusal, match="takes one of"):
            await call("gui_set", id="comboBoxFilterSize", value="4")
        with pytest.raises(Refusal, match="comboBoxRefType is disabled"):
            await call("gui_set", id="comboBoxRefType", value="Mean")
        with pytest.raises(Refusal, match="no control 'nope'"):
            await call("gui_click", id="nope")
        with pytest.raises(Refusal, match="no file dialog is open"):
            await call("gui_file_dialog", path=str(scan))
        # A failure in a button's background work comes back as an error.
        await call("gui_click", id="MainWindow/Fitting")
        await call("gui_set", id="groupBox_14", value=True)
        r = await call("gui_click", id="pushButtonLoadH5")
        assert r["state"] == "idle" and r["log"][-1].endswith("not found")


async def test_a_screenshot_is_a_png_of_the_window(scan):
    async with window(scan) as call:
        await agree(call)
        meta = await call("gui_screenshot")
        png = base64.b64decode(call.content[1].data)
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and meta["width"] > 400 and meta["height"] > 300
        small = await call("gui_screenshot", id="pushButtonLoad")
        assert small["width"] < meta["width"]
        # Typing goes to the control named.
        await call("gui_key", id="lineEditFilePath", text="abc")
        assert (await call("gui_get", id="lineEditFilePath"))["value"] == "abc"
        await call("gui_key", id="lineEditFilePath", keys="Backspace")
        assert (await call("gui_get", id="lineEditFilePath"))["value"] == "ab"


async def test_a_drop_down_menu_item_is_clicked(scan):
    async with window(scan) as call:
        await agree(call)
        await load(call, scan)
        y_axis = "widgetImageStack/Y-axis origin is at the bottom"
        r = await call("gui_click", id=y_axis, menu=True)
        (menu,) = [w for w in r["windows"] if w.get("menu")]
        assert r["state"] == "dialog"
        items = await call("gui_controls", under=menu["id"], kind="menu_item")
        assert [i["id"] for i in items] == ["QMenu/Set Y-axis origin at the bottom", "QMenu/Set Y-axis origin at the top"]
        # Like its user, a tool reaches nothing else while the menu is open.
        with pytest.raises(Refusal, match="pushButtonLoad is behind the open menu QMenu"):
            await call("gui_click", id="pushButtonLoad")
        assert (await call("gui_key", keys="Escape"))["state"] == "idle"
        await call("gui_click", id=y_axis, menu=True)
        down = "QMenu/Set Y-axis origin at the top"
        assert (await call("gui_click", id=down))["state"] == "idle"
        labels = [c["label"] for c in await call("gui_controls", under="widgetImageStack", match="Y-axis")]
        assert labels == ["Y-axis origin is at the top"]


async def test_a_mask_drawn_with_the_mouse_limits_the_fit(scan):
    async with window(scan) as call:
        await agree(call)
        await load(call, scan)
        await call("gui_click", id="MainWindow/Fitting")
        for name in ("spinBoxNumPreEdge", "spinBoxNumPostEdge"):
            await call("gui_set", id=name, value=3)
        await call("gui_click", id="pushButtonThickness")
        assert (await call("gui_set", id="frameMask/Rectangle selection", value=True))["control"]["value"] is True
        await call("gui_mouse", id="widgetImageStack/Plot2D", action="drag", points=[[20, 20], [40, 30]])
        r = await call("gui_click", id="pushButtonFitting")
        assert r["errors"] == [] and r["log"][-1].endswith("peak fitting... done")
        peak = next(i for i in (await call("gui_plot", id="widgetImageStack/Plot2D"))["images"] if i.get("active"))
        fitted = SIZE * SIZE - peak["nan"]
        assert 150 <= fitted <= 250  # the 20 x 10 px rectangle, give or take its edge


async def test_a_wait_outlasts_work_longer_than_one_call(scan):
    async with window(scan) as call:
        await agree(call)
        await load(call, scan)
        await call("gui_set", id="checkBoxAutoAlign", value=True)
        await call("gui_set", id="spinBoxAutoAlignNum", value=30)
        r = await call("gui_click", id="pushButtonAuto", wait_s=0)
        assert r["state"] == "busy" and r["busy"] == ["pushButtonAuto"]
        while r["state"] == "busy":
            r = await call("gui_wait", wait_s=5)
        assert r["state"] == "dialog" and r["windows"][0]["text"] == "Alignment finished"
        assert any(line.endswith("30 / 30 aligning...") for line in await call("gui_log", last=200))
