# TXM-Pal
## TXM Analysis software

### Download (Windows)
A single-file build needs no Python: download `TXM-Pal-<version>.exe` from
the [latest release](https://github.com/physwkim/TXM-Pal/releases/latest)
and run it. The first start takes a while, as the file unpacks itself.

### Installation from source
1) download miniconda3
2) Launch "Anaconda Prompt(miniconda3)" for windows
3) Install git
    - conda install git
4) Download TXM-Pal repo
    - cd \
    - mkdir codes
    - cd codes
    - git clone https://github.com/physwkim/TXM-Pal.git
5) Create python environment
    - conda env create -f ./env.yaml
6) Activate environment
    - conda activate txm-pal
7) Install rust library (On windows)
    - pip install https://github.com/physwkim/TXM-Pal-core/releases/download/v0.1.9/txm_pal_core-0.1.9-cp312-none-win_amd64.whl
8) Run main.py
    - python main.py

### MCP
`python main.py --mcp` opens the same window and serves it as an MCP server
over stdio: an agent operates it as its user does, and the user watches.
`gui_controls` lists every control shown, `gui_set` edits one, `gui_click`
presses a button or menu item, `gui_file_dialog` answers a file chooser,
`gui_mouse` and `gui_key` draw and type, `gui_plot` and `gui_screenshot` read
the result.

Claude Code:

    claude mcp add txm-pal -- conda run --no-capture-output -n txm-pal python C:\codes\TXM-Pal\main.py --mcp

With the downloaded exe, in place of the conda command:

    claude mcp add txm-pal -- C:\path\to\TXM-Pal-<version>.exe --mcp

The window opens with its citation agreement, which the agent shows the user
before it presses Agree.

Tests (they open the window, so they need a display):

    pip install pytest
    python -m pytest tests

### Build library [Optional]
1) Install rustup
    https://rustup.rs/#
2) Download submodule
    - git submodule update --init --recursive
3) cd TXM-Pal/lib
4) conda activate txm-pal
5) Install library
    maturin develop -r
