"""Pointer (touchscreen) input and core options, as used by the Nintendo DS core.

Whether a pointer press reaches the DS needs a program that reads the touchscreen; that is
checked end to end in the game-agent project with a homebrew probe ROM. These tests cover
the Python API and that options reach the core.
"""

import gc

import numpy as np
import pytest

import stable_retro as retro

from .test_ds_runtime import write_display_rom

Emulator = retro.RetroEmulator


@pytest.fixture(autouse=True)
def default_options():
    Emulator.reset_core_options()
    yield
    Emulator.reset_core_options()


@pytest.fixture
def ds_rom(tmp_path):
    if "NintendoDs" not in retro.data.EMU_CORES:
        pytest.skip("Nintendo DS core is not installed")
    return str(write_display_rom(tmp_path / "display.nds"))


def boot(rom, frames=120):
    gc.collect()  # one emulator per process: make sure the previous one is gone
    emulator = Emulator(rom)
    for _ in range(frames):
        emulator.step()
    return emulator


def test_core_options_round_trip():
    defaults = Emulator.core_options()
    # The core compares values case-sensitively; "Touch" reads RETRO_DEVICE_POINTER.
    assert defaults["melonds_touch_mode"] == "Touch"
    assert defaults["melonds_screen_layout"] == "Bottom Only"
    Emulator.set_core_option("melonds_screen_layout", "Top/Bottom")
    Emulator.set_core_option("some_new_option", "x")
    options = Emulator.core_options()
    assert options["melonds_screen_layout"] == "Top/Bottom" and options["some_new_option"] == "x"
    Emulator.reset_core_options()
    assert Emulator.core_options() == defaults


def test_layout_option_reaches_the_core(ds_rom):
    emulator = boot(ds_rom)
    bottom_only = emulator.get_screen().copy()
    assert bottom_only.shape == (192, 256, 3)
    del emulator
    Emulator.set_core_option("melonds_screen_layout", "Top/Bottom")
    emulator = boot(ds_rom)
    image = emulator.get_screen()
    assert image.shape == (384, 256, 3)
    assert np.array_equal(image[192:], bottom_only)  # the touchscreen is the lower half
    del emulator


def test_set_pointer_validates_and_round_trips(ds_rom):
    emulator = boot(ds_rom, 1)
    assert emulator.get_pointer() == (0, 0, False)
    emulator.set_pointer(-32768, 32767)
    assert emulator.get_pointer() == (-32768, 32767, True)
    emulator.set_pointer(10, -20, pressed=False, player=1)
    assert emulator.get_pointer(1) == (10, -20, False)
    for x, y in [(-32769, 0), (0, 32768)]:
        with pytest.raises((ValueError, IndexError)):
            emulator.set_pointer(x, y)
    with pytest.raises(RuntimeError):
        emulator.set_pointer(0, 0, player=Emulator.max_players)
    del emulator
