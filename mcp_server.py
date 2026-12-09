"""MCP server inside the TXM-Pal GUI: `python main.py --mcp`.

The server speaks MCP over stdio from a thread of the GUI process. Its tools
act on the window's own widgets, on the Qt thread, so a tool call does what
the same click, edit or drag by hand does and the user sees it happen.
"""
import os
import sys


def _claim_stdout():
    """stdout is the MCP wire: keep it under another descriptor and send what
    the app or a library prints to stderr."""
    wire = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return wire


# Before the imports below, any of which may print.
_WIRE = _claim_stdout() if "--mcp" in sys.argv else None

import base64
import io
import json
import math
import threading
import time
import warnings
from collections import Counter
from typing import Annotated, Any, Literal

import anyio
import anyio.to_thread
import numpy as np
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.stdio import stdio_server
from mcp_types import CallToolResult, ImageContent, TextContent
from pydantic import Field
from silx.gui import qt
from silx.gui.plot import PlotWidget
from silx.gui.plot.tools.roi import RegionOfInterestManager
from silx.gui.utils.concurrent import submitToQtMainThread
from silx.gui.widgets.ThreadPoolPushButton import ThreadPoolPushButton

WAIT_MAX_S = 45.0  # one call, under the 60 s tool timeout MCP clients default to
POLL_S = 0.05
SHOT_MAX_PX = 1400

INSTRUCTIONS = """\
TXM-Pal: XANES imaging analysis of TXM energy stacks. This server runs inside
the TXM-Pal window and its tools operate that window as its user would.

gui_controls lists what can be operated; gui_set edits a value, gui_click
presses a button, gui_mouse draws or drags on a plot, gui_key types.
gui_screenshot and gui_plot show the result. Every tool returns the window's
state with the log lines and errors since the last call. A button's work runs
in the background: gui_click waits for it, and gui_wait goes on waiting when
the state is still "busy". State "dialog" means a dialog or menu is open and
must be answered first: its buttons and items are controls under the id
gui_state gives, and gui_file_dialog answers a file chooser.

The toolbar buttons Preprocessing, Fitting and Spectrum Viewer switch the
control panel; only the shown panel's controls can be operated.

TXM-Pal opens with its citation agreement. Tell the user what it asks them
to cite and press Agree only on their word."""


class Refused(Exception):
    """What the GUI would not let its user do either."""


def on_gui(fn, *args, **kwargs):
    """`fn` run on the Qt thread, from a tool's thread."""
    return submitToQtMainThread(fn, *args, **kwargs).result()


def _plain(text):
    if text and qt.Qt.mightBeRichText(text):
        text = qt.QTextDocumentFragment.fromHtml(text).toPlainText()
    return " ".join((text or "").replace("&", "").split())


def _json(value):
    """`value` as JSON can carry it: numpy scalars as numbers, NaN and
    infinity as null."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return value


def _kind(w):
    if isinstance(w, PlotWidget):
        return "plot"
    if isinstance(w, qt.QCheckBox):
        return "checkbox"
    if isinstance(w, qt.QRadioButton):
        return "radio"
    if isinstance(w, qt.QAbstractButton):
        return "button"
    if isinstance(w, (qt.QSpinBox, qt.QDoubleSpinBox)):
        return "number"
    if isinstance(w, qt.QComboBox):
        return "choice"
    if isinstance(w, qt.QLineEdit):
        return "text"
    if isinstance(w, (qt.QSlider, qt.QDial)):
        return "slider"
    if isinstance(w, qt.QGroupBox) and w.isCheckable():
        return "group"
    if isinstance(w, (qt.QPlainTextEdit, qt.QTextEdit)):
        return "textarea"
    if isinstance(w, qt.QTabBar):
        return "tabs"
    if isinstance(w, qt.QAbstractItemView) and not isinstance(w, qt.QHeaderView):
        return "table"
    if isinstance(w, qt.QLabel):
        return "label"
    return None


def _label(obj):
    if isinstance(obj, qt.QAction):
        return _plain(obj.text()) or _plain(obj.toolTip())
    if isinstance(obj, qt.QToolButton) and obj.defaultAction() is not None:
        return _label(obj.defaultAction())
    if isinstance(obj, (qt.QAbstractButton, qt.QLabel)):
        return _plain(obj.text()) or _plain(obj.toolTip())
    if isinstance(obj, qt.QGroupBox):
        return _plain(obj.title())
    return _plain(obj.toolTip())


def _children(w):
    """`w`'s widgets down the tree, in layout order, without other windows
    and without the parts a spin box or combo box is made of."""
    for c in w.children():
        if not isinstance(c, qt.QWidget) or c.isWindow():
            continue
        yield c
        if not isinstance(c, (qt.QAbstractSpinBox, qt.QComboBox)):
            yield from _children(c)


def _later(obj, slot):
    """Have the event loop call `obj`'s Qt slot `slot`. Not a call from
    here: what it does may open a dialog, whose event loop would then run
    inside a Python call that holds the GIL, and every tool thread with it."""
    qt.QMetaObject.invokeMethod(obj, slot, qt.Qt.QueuedConnection)


class Gui:
    """The application's windows as controls. Every method runs on the Qt
    thread."""

    def __init__(self, app):
        self.app = app
        self.errors = []
        self.log_seen = 0
        self._hooked = set()
        previous = sys.excepthook

        def hook(kind, value, tb):
            # An exception in a slot ends here, not in the caller of click().
            self.errors.append(f"{kind.__name__}: {value}")
            previous(kind, value, tb)

        sys.excepthook = hook

    # -- the controls and their ids

    def roots(self):
        tops = [w for w in self.app.topLevelWidgets() if w.isVisible()]
        return sorted(tops, key=lambda w: not isinstance(w, qt.QMainWindow) or w.parent() is not None)

    def index(self):
        """{id: (control, its window, its widget)} of every window shown: a
        menu item's widget is its menu. A control with an object name of its
        own goes by it; another by the nearest named widget around it and
        its label."""
        roots = self.roots()
        names = Counter()
        for root in roots:
            names.update(n for n in (w.objectName() for w in (root, *_children(root))) if n)
        out = {}

        def unique(base):
            key, n = base, 1
            while key in out:
                n += 1
                key = f"{base}#{n}"
            return key

        def walk(w, root, anchor):
            name = w.objectName()
            named = bool(name) and names[name] == 1
            kind = _kind(w)
            if kind is not None:
                key = name if named else unique(f"{anchor}/{_label(w)[:40].strip() or type(w).__name__}")
                out[key] = (w, root, w)
                self._hook(w, key)
            if isinstance(w, (qt.QMenu, qt.QMenuBar)):
                for a in w.actions():
                    if not a.isSeparator():
                        out[unique(f"{anchor}/{_label(a)}")] = (a, root, w)
            if isinstance(w, (qt.QAbstractSpinBox, qt.QComboBox)):
                return
            inner = name if named else anchor
            for c in w.children():
                if isinstance(c, qt.QWidget) and not c.isWindow():
                    walk(c, root, inner)

        for root in roots:
            name = root.objectName()
            key = unique(name if name and names[name] == 1 else type(root).__name__)
            out[key] = (root, root, root)
            walk(root, root, key)
        return out

    def _hook(self, w, key):
        if isinstance(w, ThreadPoolPushButton) and id(w) not in self._hooked:
            self._hooked.add(id(w))
            w.failed.connect(lambda e, key=key: self.errors.append(f"{key}: {type(e).__name__}: {e}"))

    def find(self, key, index=None):
        index = index or self.index()
        if key not in index:
            raise Refused(f"no control {key!r}: gui_controls lists them")
        return index[key][0]

    def usable(self, key):
        index = self.index()
        obj = self.find(key, index)
        front = self.app.activePopupWidget() or self.app.activeModalWidget()
        if front is not None and index[key][1] is not front:
            name = next(k for k, (o, _, _) in index.items() if o is front)
            raise Refused(f"{key} is behind the open {'menu' if isinstance(front, qt.QMenu) else 'dialog'} {name}")
        if isinstance(obj, qt.QAction):
            if not obj.isEnabled():
                raise Refused(f"{key} is disabled")
            return obj
        if not obj.isVisible():
            raise Refused(f"{key} is not shown: show its panel or window first")
        if not obj.isEnabled():
            raise Refused(f"{key} is disabled")
        return obj

    # -- reading

    def describe(self, key, obj, hidden=False):
        d = {"id": key}
        if isinstance(obj, qt.QAction):
            d["kind"] = "menu_item"
            if obj.isCheckable():
                d["value"] = obj.isChecked()
            if not obj.isEnabled():
                d["enabled"] = False
            return d
        kind = _kind(obj) or "window"
        d["kind"] = kind
        label = _label(obj)
        if label and label != key and kind not in ("label", "window"):
            d["label"] = label
        if kind in ("checkbox", "radio", "group") or (kind == "button" and obj.isCheckable()):
            d["value"] = obj.isChecked()
        elif kind in ("number", "slider"):
            d["value"] = obj.value()
            d["range"] = [obj.minimum(), obj.maximum()]
        elif kind == "choice":
            d["value"] = obj.currentText()
            d["options"] = [obj.itemText(i) for i in range(obj.count())]
        elif kind == "text":
            d["value"] = obj.text()
        elif kind == "label":
            d["value"] = _plain(obj.text())
        elif kind == "tabs":
            d["value"] = obj.tabText(obj.currentIndex())
            d["options"] = [obj.tabText(i) for i in range(obj.count())]
        elif kind == "window":
            d["value"] = obj.windowTitle()
        if kind == "button" and isinstance(obj, qt.QToolButton) and obj.menu() is not None:
            d["menu"] = True
        if kind in ("text", "textarea") and obj.isReadOnly():
            d["read_only"] = True
        group = obj.parentWidget()
        while group is not None and not (isinstance(group, qt.QGroupBox) and group.title()):
            group = group.parentWidget()
        if group is not None:
            d["group"] = _plain(group.title())
        if not obj.isEnabled():
            d["enabled"] = False
        if hidden and not obj.isVisible():
            d["hidden"] = True
        return d

    def controls(self, under, kind, match, hidden, labels):
        index = self.index()
        within = None
        if under is not None:
            within = index[under][0] if under in index else self.container(under)
        out = []
        for key, (obj, root, owner) in index.items():
            if obj is root and under is None:
                continue
            if within is not None and not (owner is within or within.isAncestorOf(owner)):
                continue
            if not isinstance(obj, qt.QAction) and not (hidden or obj.isVisible()):
                continue
            d = self.describe(key, obj, hidden)
            if d["kind"] == "label" and not (labels or kind == "label"):
                continue
            if kind is not None and d["kind"] != kind:
                continue
            if match and match.lower() not in json.dumps(d).lower():
                continue
            out.append(d)
        return out

    def container(self, name):
        for root in self.roots():
            for w in (root, *_children(root)):
                if w.objectName() == name:
                    return w
        raise Refused(f"no control or widget named {name!r}")

    def detail(self, key):
        obj = self.find(key)
        d = self.describe(key, obj, hidden=True)
        if d["kind"] == "textarea":
            d["value"] = obj.toPlainText()
        elif d["kind"] == "table":
            model = obj.model()
            rows, cols = (model.rowCount(), model.columnCount()) if model is not None else (0, 0)
            d["columns"] = [str(model.headerData(c, qt.Qt.Horizontal)) for c in range(cols)]
            d["rows"] = [[_json(model.index(r, c).data()) for c in range(cols)] for r in range(rows)]
        elif d["kind"] == "number":
            d["step"] = obj.singleStep()
        return d

    def windows(self, index=None):
        index = index or self.index()
        main = next((w for w in self.roots() if isinstance(w, qt.QMainWindow) and w.parent() is None), None)
        out = []
        for key, (obj, root, _) in index.items():
            if obj is not root or root is main:
                continue
            w = {"id": key, "class": type(root).__name__, "title": root.windowTitle()}
            if root.isModal():
                w["modal"] = True
            if isinstance(root, qt.QMenu):
                w["menu"] = True
            if isinstance(root, qt.QMessageBox):
                w["text"] = _plain(" ".join(filter(None, (root.text(), root.informativeText()))))
            elif isinstance(root, qt.QFileDialog):
                w["file_dialog"] = {
                    "save": root.acceptMode() == qt.QFileDialog.AcceptSave,
                    "selects": "directory" if root.fileMode() == qt.QFileDialog.Directory else "file",
                    "directory": root.directory().absolutePath(),
                    "name_filters": list(root.nameFilters()),
                }
            elif isinstance(root, qt.QDialog):
                w["text"] = " ".join(_plain(c.text()) for c in _children(root) if isinstance(c, qt.QLabel))[:2000]
            if isinstance(root, qt.QDialog) and not isinstance(root, qt.QFileDialog):
                w["buttons"] = [
                    k for k, (o, r, _) in index.items() if r is root and _kind(o) == "button" and o.isVisible()
                ]
            out.append(w)
        return out

    def busy(self, index):
        return [k for k, (o, *_) in index.items() if isinstance(o, ThreadPoolPushButton) and o.hasPendingOperations()]

    def status(self):
        index = self.index()
        busy = self.busy(index)
        if self.app.activeModalWidget() is not None or self.app.activePopupWidget() is not None:
            state = "dialog"
        elif busy:
            state = "busy"
        else:
            state = "idle"
        return state, busy, self.windows(index)

    def report(self, state, busy, windows):
        out = {"state": state}
        if busy:
            out["busy"] = busy
        if windows:
            out["windows"] = windows
        lines = self.log_lines()
        out["log"], self.log_seen = lines[self.log_seen :], len(lines)
        out["errors"], self.errors[:] = list(self.errors), []
        return out

    def log_lines(self):
        for root in self.roots():
            log = root.findChild(qt.QPlainTextEdit, "logTextEdit")
            if log is not None:
                return log.toPlainText().splitlines()
        return []

    # -- acting

    def set(self, key, value):
        obj = self.usable(key)
        kind = "menu_item" if isinstance(obj, qt.QAction) else _kind(obj)
        if kind in ("checkbox", "radio", "menu_item") or (kind == "button" and obj.isCheckable()):
            if not isinstance(value, bool):
                raise Refused(f"{key} takes true or false")
            if kind == "menu_item" and not obj.isCheckable():
                raise Refused(f"{key} is not checkable: gui_click it")
            if obj.isChecked() != value:
                # A click, not setChecked: `clicked` is what the app listens to.
                self.click(key, False)
            return
        if kind == "group":
            obj.setChecked(bool(value))
        elif kind in ("number", "slider"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise Refused(f"{key} takes a number")
            if not obj.minimum() <= value <= obj.maximum():
                raise Refused(f"{key} takes {obj.minimum()} to {obj.maximum()}")
            obj.setValue(value if isinstance(obj, qt.QDoubleSpinBox) else int(round(value)))
        elif kind in ("choice", "tabs"):
            texts = (
                [obj.itemText(i) for i in range(obj.count())]
                if kind == "choice"
                else [obj.tabText(i) for i in range(obj.count())]
            )
            if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(texts):
                i = value
            elif value in texts:
                i = texts.index(value)
            else:
                raise Refused(f"{key} takes one of {texts}, or its index")
            obj.setCurrentIndex(i)
        elif kind == "text":
            if obj.isReadOnly():
                raise Refused(f"{key} is read-only")
            obj.setText(str(value))
            obj.textEdited.emit(obj.text())
            obj.editingFinished.emit()
        elif kind == "textarea":
            if obj.isReadOnly():
                raise Refused(f"{key} is read-only")
            obj.setPlainText(str(value))
        else:
            raise Refused(f"{key} is a {kind}: it has no value to set")

    def click(self, key, menu):
        obj = self.usable(key)
        if isinstance(obj, qt.QAction):
            # As a click on the item does: the menu closes, then it acts.
            popup = self.app.activePopupWidget()
            while popup is not None:
                popup.close()
                popup = self.app.activePopupWidget()
            _later(obj, "trigger")
        elif menu:
            if not (isinstance(obj, qt.QToolButton) and obj.menu() is not None):
                raise Refused(f"{key} has no menu")
            _later(obj, "showMenu")
        elif isinstance(obj, qt.QAbstractButton):
            _later(obj, "click")
        else:
            raise Refused(f"{key} is a {_kind(obj) or 'window'}, not a button: gui_set or gui_mouse it")

    def file_dialog(self, path, name_filter):
        dialog = self.app.activeModalWidget()
        if not isinstance(dialog, qt.QFileDialog):
            raise Refused("no file dialog is open")
        if name_filter is not None:
            if name_filter not in dialog.nameFilters():
                raise Refused(f"the dialog's name filters are {list(dialog.nameFilters())}")
            dialog.selectNameFilter(name_filter)
        path = os.path.abspath(os.path.expanduser(path))
        if dialog.acceptMode() == qt.QFileDialog.AcceptOpen and not os.path.exists(path):
            raise Refused(f"{path} does not exist")
        dialog.setDirectory(os.path.dirname(path))
        dialog.selectFile(path)
        dialog.findChild(qt.QLineEdit, "fileNameEdit").setText(path)
        _later(dialog, "accept")

    def mouse(self, key, points, action, coords, button, modifiers, wheel):
        obj = self.usable(key)
        if isinstance(obj, qt.QAction):
            raise Refused(f"{key} is a menu item: gui_click it")
        plot = obj if isinstance(obj, PlotWidget) else None
        target = plot.getWidgetHandle() if plot is not None else obj
        if coords == "data" and plot is None:
            raise Refused(f"{key} is not a plot: give its points as pixel or fraction")
        local = []
        for x, y in points:
            if coords == "data":
                x, y = plot.dataToPixel(x, y, check=False)
            elif coords == "fraction":
                x, y = x * target.width(), y * target.height()
            if not (0 <= x <= target.width() and 0 <= y <= target.height()):
                raise Refused(f"point {[x, y]} px is outside {key} ({target.width()} x {target.height()} px)")
            local.append(qt.QPointF(x, y))
        btn = {"left": qt.Qt.LeftButton, "right": qt.Qt.RightButton, "middle": qt.Qt.MiddleButton}[button]
        mods = qt.Qt.NoModifier
        for m in modifiers:
            mods |= {"shift": qt.Qt.ShiftModifier, "ctrl": qt.Qt.ControlModifier, "alt": qt.Qt.AltModifier}[m]

        def send(kind, p, pressed, held):
            # To the widget under the point, as the window system delivers
            # it, and posted for the reason _later gives.
            w = target.childAt(p.toPoint()) or target
            at = qt.QPointF(w.mapFrom(target, p.toPoint()))
            glob = qt.QPointF(w.mapToGlobal(at.toPoint()))
            if kind == qt.QEvent.Wheel:
                delta = qt.QPoint(0, 120 * wheel)
                e = qt.QWheelEvent(at, glob, qt.QPoint(), delta, qt.Qt.NoButton, mods, qt.Qt.NoScrollPhase, False)
            else:
                e = qt.QMouseEvent(kind, at, glob, pressed, held, mods)
            qt.QApplication.postEvent(w, e)

        if action == "drag" and len(local) < 2:
            raise Refused("a drag takes two points or more")
        none = qt.Qt.NoButton
        if action == "wheel":
            for p in local:
                send(qt.QEvent.Wheel, p, none, none)
        elif action == "move":
            for p in local:
                send(qt.QEvent.MouseMove, p, none, none)
        elif action == "drag":
            send(qt.QEvent.MouseMove, local[0], none, none)
            send(qt.QEvent.MouseButtonPress, local[0], btn, btn)
            for a, b in zip(local, local[1:]):
                for i in range(1, 9):
                    send(qt.QEvent.MouseMove, a + (b - a) * (i / 8), none, btn)
            send(qt.QEvent.MouseButtonRelease, local[-1], btn, none)
        else:
            for p in local:
                send(qt.QEvent.MouseMove, p, none, none)
                send(qt.QEvent.MouseButtonPress, p, btn, btn)
                send(qt.QEvent.MouseButtonRelease, p, btn, none)
                if action == "double_click":
                    send(qt.QEvent.MouseButtonDblClick, p, btn, btn)
                    send(qt.QEvent.MouseButtonRelease, p, btn, none)

    def key(self, key, keys, text):
        if key is not None:
            target = self.usable(key)
        else:
            app = self.app
            target = app.activePopupWidget() or app.focusWidget() or app.activeModalWidget() or app.activeWindow()
        if target is None or isinstance(target, qt.QAction):
            raise Refused("no widget to type into: give an id")
        if isinstance(target, PlotWidget):
            target = target.getWidgetHandle()
        events = []
        if keys is not None:
            seq = qt.QKeySequence(keys)
            if seq.count() != 1 or seq[0].key() == qt.Qt.Key_unknown:
                raise Refused(f"{keys!r} is not a key: write it as Delete, Return, Ctrl+A")
            events.append((seq[0].key(), seq[0].keyboardModifiers(), ""))
        events += [(qt.Qt.Key_unknown, qt.Qt.NoModifier, ch) for ch in text or ""]
        if not events:
            raise Refused("give keys or text")

        target.setFocus()
        for k, mods, ch in events:
            for kind in (qt.QEvent.KeyPress, qt.QEvent.KeyRelease):
                qt.QApplication.postEvent(target, qt.QKeyEvent(kind, k, mods, ch))

    def screenshot(self, key):
        index = self.index()
        obj = self.find(key, index) if key is not None else next(iter(index.values()))[0]
        if isinstance(obj, qt.QAction):
            raise Refused(f"{key} is a menu item")
        pix = obj.grab()
        if pix.width() > SHOT_MAX_PX:
            pix = pix.scaledToWidth(SHOT_MAX_PX, qt.Qt.SmoothTransformation)
        buf = qt.QBuffer()
        buf.open(qt.QIODevice.WriteOnly)
        pix.save(buf, "PNG")
        return bytes(buf.data()), {"width": pix.width(), "height": pix.height()}

    def plot(self, key, max_points):
        plot = self.find(key)
        if not isinstance(plot, PlotWidget):
            raise Refused(f"{key} is not a plot")

        def thin(a):
            a = np.asarray(a, dtype=float)
            return _json(a[:: max(1, math.ceil(a.size / max_points))])

        out = {
            "title": plot.getGraphTitle(),
            "x": {"label": plot.getXAxis().getLabel(), "limits": _json(plot.getXAxis().getLimits())},
            "y": {"label": plot.getYAxis().getLabel(), "limits": _json(plot.getYAxis().getLimits())},
            "widget_px": [plot.getWidgetHandle().width(), plot.getWidgetHandle().height()],
        }
        out["curves"] = [
            {"legend": c.getName(), "points": len(c.getXData(copy=False)), "x": thin(c.getXData()), "y": thin(c.getYData())}
            for c in plot.getAllCurves()
        ]
        out["histograms"] = [
            {"legend": h.getName(), "edges": thin(h.getBinEdgesData()), "values": thin(h.getValueData())}
            for h in plot.getItems()
            if type(h).__name__ == "Histogram"
        ]
        active = plot.getActiveImage()
        images = []
        for im in plot.getAllImages():
            data = np.asarray(im.getData(copy=False))
            d = {"legend": im.getName(), "shape": list(data.shape), "dtype": str(data.dtype)}
            if im is active:
                d["active"] = True
            if data.size and data.ndim == 2:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    d.update(
                        min=_json(float(np.nanmin(data))),
                        max=_json(float(np.nanmax(data))),
                        mean=_json(float(np.nanmean(data))),
                        nan=int(np.isnan(data).sum()),
                    )
            images.append(d)
        out["images"] = images
        out["markers"] = [
            {"legend": m.getName(), "x": _json(m.getXPosition()), "y": _json(m.getYPosition()), "text": m.getText()}
            for m in plot.getItems()
            if type(m).__name__ in ("Marker", "XMarker", "YMarker")
        ]
        rois = []
        for manager in plot.findChildren(RegionOfInterestManager):
            for roi in manager.getRois():
                d = {"name": roi.getName(), "type": type(roi).__name__}
                for field, get in (
                    ("position", "getPosition"),
                    ("center", "getCenter"),
                    ("radius", "getRadius"),
                    ("origin", "getOrigin"),
                    ("size", "getSize"),
                    ("points", "getPoints"),
                ):
                    if hasattr(roi, get):
                        d[field] = _json(getattr(roi, get)())
                if not roi.isVisible():
                    d["hidden"] = True
                rois.append(d)
        out["rois"] = rois
        return out


def build(gui: Gui) -> MCPServer:
    server = MCPServer("txm-pal", instructions=INSTRUCTIONS)

    def settle(wait_s):
        """The window's state once the work under way ends, a dialog opens or
        `wait_s` passes. An action a tool has just queued is done by then:
        the event loop reaches it before this asks."""
        deadline = time.monotonic() + wait_s
        while True:
            state, busy, windows = on_gui(gui.status)
            if state != "busy" or time.monotonic() >= deadline:
                # One more turn of the event loop: the work's last updates
                # to the window are queued behind its end.
                return on_gui(lambda: gui.report(*gui.status()))
            time.sleep(POLL_S)

    async def call(fn, *args):
        def run():
            try:
                return fn(*args)
            except Refused as e:
                raise ToolError(str(e)) from e
            except ToolError:
                raise
            except Exception as e:
                raise ToolError(f"{type(e).__name__}: {e}") from e

        return await anyio.to_thread.run_sync(run)

    Wait = Annotated[float, Field(ge=0, le=WAIT_MAX_S)]

    @server.tool()
    async def gui_state() -> dict[str, Any]:
        """The window's state: "idle", "busy" (with the buttons whose work is
        running) or "dialog" (a dialog or menu is open and must be answered),
        the other windows open with their text and buttons, and the log lines
        and errors since the last call."""
        return await call(settle, 0.0)

    @server.tool()
    async def gui_controls(
        under: str | None = None,
        kind: str | None = None,
        match: str | None = None,
        include_hidden: bool = False,
        include_labels: bool = False,
    ) -> list[dict[str, Any]]:
        """The controls shown: id, kind (button, checkbox, radio, number,
        choice, text, slider, group, tabs, table, textarea, plot, menu_item),
        label, value, range or options, and the group box it is in. `under`
        keeps those inside one control, window or named widget, `kind` one
        kind, `match` those whose description contains the text.
        `include_hidden` adds the controls of panels not shown,
        `include_labels` the text labels."""
        return await call(lambda: on_gui(gui.controls, under, kind, match, include_hidden, include_labels))

    @server.tool()
    async def gui_get(id: str) -> dict[str, Any]:
        """Control `id` in full: a text area's text, a table's rows."""
        return await call(lambda: on_gui(gui.detail, id))

    @server.tool()
    async def gui_set(id: str, value: bool | float | str, wait_s: Wait = 10.0) -> dict[str, Any]:
        """Set control `id` as its user would: true or false for a checkbox,
        radio, checkable button, group or menu item; a number in range for a
        number or slider; an option's text or index for a choice or tabs; the
        text of a text field. Returns the control and the window's state."""

        def run():
            on_gui(gui.set, id, value)
            report = settle(wait_s)
            return {"control": on_gui(gui.detail, id), **report}

        return await call(run)

    @server.tool()
    async def gui_click(id: str, menu: bool = False, wait_s: Wait = 30.0) -> dict[str, Any]:
        """Click button or menu item `id`, or open the button's drop-down
        menu when `menu`. Waits until the work it starts ends, a dialog or
        menu opens, or `wait_s` passes, and returns the window's state."""
        def run():
            on_gui(gui.click, id, menu)
            return settle(wait_s)

        return await call(run)

    @server.tool()
    async def gui_wait(wait_s: Wait = 30.0) -> dict[str, Any]:
        """Wait while the state is "busy", `wait_s` at most, and return the
        window's state."""
        return await call(settle, wait_s)

    @server.tool()
    async def gui_file_dialog(path: str, name_filter: str | None = None, wait_s: Wait = 30.0) -> dict[str, Any]:
        """Answer the open file dialog with `path`, the file or directory it
        asks for, after choosing `name_filter` (one of the dialog's, which
        decides a saved file's format). Returns the window's state: saving
        over a file opens a dialog that asks first."""
        def run():
            on_gui(gui.file_dialog, path, name_filter)
            return settle(wait_s)

        return await call(run)

    @server.tool()
    async def gui_mouse(
        id: str,
        points: list[tuple[float, float]],
        action: Literal["click", "double_click", "drag", "move", "wheel"] = "click",
        coords: Literal["data", "pixel", "fraction"] = "data",
        button: Literal["left", "right", "middle"] = "left",
        modifiers: list[Literal["shift", "ctrl", "alt"]] = [],
        wheel: int = 1,
        wait_s: Wait = 10.0,
    ) -> dict[str, Any]:
        """Use the mouse on control `id`: click or double-click each of
        `points` in turn, drag from the first through the rest, move over
        them, or turn the wheel `wheel` notches at them (negative: toward
        the user). Points are [x, y] in a plot's data coordinates, or for any
        control in pixels from its top left or as fractions of its size.
        What it does is the plot's current mouse mode: zoom, pan, a ROI or
        mask tool chosen by its button first. Returns the window's state."""

        def run():
            on_gui(gui.mouse, id, points, action, coords, button, modifiers, wheel)
            return settle(wait_s)

        return await call(run)

    @server.tool()
    async def gui_key(
        keys: str | None = None, text: str | None = None, id: str | None = None, wait_s: Wait = 10.0
    ) -> dict[str, Any]:
        """Press `keys` (one key, with its modifiers: Delete, Return, Ctrl+A)
        and then type `text`, in control `id`, or else in the open menu
        or the widget with the keyboard focus. Returns the window's state."""
        def run():
            on_gui(gui.key, id, keys, text)
            return settle(wait_s)

        return await call(run)

    @server.tool()
    async def gui_screenshot(id: str | None = None) -> CallToolResult:
        """An image of control or window `id`, or of the main window."""
        png, meta = await call(lambda: on_gui(gui.screenshot, id))
        image = ImageContent(type="image", data=base64.b64encode(png).decode(), mime_type="image/png")
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(meta)), image], structured_content=meta)

    @server.tool()
    async def gui_plot(id: str, max_points: Annotated[int, Field(ge=2, le=20000)] = 500) -> dict[str, Any]:
        """What plot `id` shows, as numbers: title, axis labels and limits,
        each curve's and histogram's data (thinned to `max_points`), each
        image's shape and statistics, the markers and the ROIs with their
        geometry in data coordinates."""
        return await call(lambda: on_gui(gui.plot, id, max_points))

    @server.tool()
    async def gui_log(last: Annotated[int, Field(ge=1, le=1000)] = 50) -> list[str]:
        """The last `last` lines of the window's log."""
        return await call(lambda: on_gui(gui.log_lines)[-last:])

    return server


def start(app):
    """Serve MCP on the stdout claimed at import, operating `app`'s windows,
    until the client goes; then close them."""
    # A native file dialog has no widgets to operate.
    qt.QCoreApplication.setAttribute(qt.Qt.AA_DontUseNativeDialogs)
    server = build(Gui(app))

    async def serve():
        wire = io.TextIOWrapper(os.fdopen(_WIRE, "wb"), encoding="utf-8", newline="\n")
        async with stdio_server(stdout=anyio.wrap_file(wire)) as (read, write):
            low = server._lowlevel_server
            await low.run(read, write, low.create_initialization_options())

    def run():
        try:
            anyio.run(serve)
        finally:
            submitToQtMainThread(app.closeAllWindows)

    threading.Thread(target=run, name="mcp", daemon=True).start()
