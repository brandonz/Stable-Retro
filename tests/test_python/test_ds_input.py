"""Pointer (touchscreen) input and core options, as used by the Nintendo DS core.

Whether a pointer press reaches the DS needs a program that reads the touchscreen; that is
checked end to end in the game-agent project with a homebrew probe ROM. These tests cover
the Python API and that options reach the core.
"""

import ctypes
import gc
import hashlib
import json
import pickle
import subprocess
import sys
import textwrap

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


@pytest.fixture
def ds_game(tmp_path):
    """A custom integration around the display ROM whose metadata.json asks for Top/Bottom."""
    if "NintendoDs" not in retro.data.EMU_CORES:
        pytest.skip("Nintendo DS core is not installed")
    game = tmp_path / "DsDisplay-NintendoDs-v0"
    game.mkdir()
    rom = write_display_rom(game / "rom.nds")
    (game / "rom.sha").write_text(hashlib.sha1(rom.read_bytes()).hexdigest())
    (game / "data.json").write_text(json.dumps({"info": {}}))
    (game / "scenario.json").write_text(
        json.dumps({"done": {"variables": {}}, "reward": {"variables": {}}}),
    )
    metadata = {"core_options": {"melonds_screen_layout": "Top/Bottom"}}
    (game / "metadata.json").write_text(json.dumps(metadata))
    retro.data.Integrations.add_custom_path(str(tmp_path))
    yield game.name
    retro.data.Integrations.clear_custom_paths()


def make(game, **kwargs):
    gc.collect()  # one emulator per process
    return retro.make(
        game,
        state=retro.State.NONE,
        inttype=retro.data.Integrations.CUSTOM_ONLY,
        render_mode=None,  # headless: no display needed
        **kwargs,
    )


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


def test_frames_are_rgb(ds_rom):
    """The display ROM fills the top half with DS colour 0x001f (red) and the bottom half
    with 0x03e0 (green). XRGB8888 frames used to come out as BGR on CPUs without SSSE3."""
    emulator = boot(ds_rom)
    image = emulator.get_screen().astype(int)
    red, green = image[0, 0], image[-1, 0]
    assert red[0] > 240 and red[1] == red[2] == 0
    assert green[1] > 240 and green[0] == green[2] == 0
    del emulator


def test_env_takes_core_options_from_metadata_and_keyword(ds_game):
    env = make(ds_game)
    assert env.core_options == {"melonds_screen_layout": "Top/Bottom"}
    assert env.reset()[0].shape == (384, 256, 3)
    env.close()

    env = make(ds_game, core_options={"melonds_screen_layout": "Bottom Only"})  # keyword wins
    assert env.reset()[0].shape == (192, 256, 3)
    env.close()

    # The keyword adds to metadata.json; the 10-row gap sits between the two screens.
    env = make(ds_game, core_options={"melonds_screen_gap": "10"})
    assert env.reset()[0].shape == (394, 256, 3)
    env.close()

    # Options of an earlier env, or set by hand before make(), do not leak into the next
    # one. metadata.json does not set the gap, so only RetroEnv's reset removes it.
    env = make(ds_game)
    assert env.reset()[0].shape == (384, 256, 3)
    env.close()
    Emulator.set_core_option("melonds_screen_gap", "20")
    env = make(ds_game)
    assert env.reset()[0].shape == (384, 256, 3)
    env.close()


def test_env_pickles_with_its_core_options(ds_game):
    env = make(ds_game, core_options={"melonds_screen_layout": "Bottom Only"})
    blob = pickle.dumps(env)
    env.close()
    env = pickle.loads(blob)
    assert env.reset()[0].shape == (192, 256, 3)
    env.close()


def test_env_reset_lifts_the_pen(ds_game):
    env = make(ds_game)
    env.reset()
    env.unwrapped.em.set_pointer(100, -200)
    env.step(env.action_space.sample() * 0)
    assert env.unwrapped.em.get_pointer() == (100, -200, True)
    env.reset()
    assert env.unwrapped.em.get_pointer() == (0, 0, False)
    env.close()


def test_options_do_not_leak_when_the_core_stays_loaded(ds_game):
    """A core that stays loaded keeps its option values (here ctypes holds it, as in
    test_core_runtime). An option an earlier env set goes back to the core's default."""
    keep_loaded = ctypes.CDLL(retro.get_core_path("NintendoDs"))  # never unloaded
    env = make(ds_game, core_options={"melonds_screen_gap": "10"})
    assert env.reset()[0].shape == (394, 256, 3)
    env.close()
    env = make(ds_game)
    assert env.reset()[0].shape == (384, 256, 3)
    env.close()
    del keep_loaded


def test_unloaded_core_starts_from_its_built_in_values(ds_game, tmp_path):
    """Normally the core is unloaded between emulators, so an option an earlier env set and
    the next one does not gets the core's built-in value, as in a fresh process. melonDS's
    built-in small screen for the hybrid layout is Top; its declared default is Bottom. Runs
    in a new process, where nothing else holds the core."""
    script = textwrap.dedent(
        """
        import gc, hashlib, sys
        import numpy as np
        import stable_retro as retro

        retro.data.Integrations.add_custom_path(sys.argv[1])

        def frame(**options):
            gc.collect()
            env = retro.make(
                sys.argv[2],
                state=retro.State.NONE,
                inttype=retro.data.Integrations.CUSTOM_ONLY,
                render_mode=None,
                core_options={"melonds_screen_layout": "Hybrid Top", **options},
            )
            env.reset()
            for _ in range(60):
                obs = env.step(np.zeros(env.action_space.shape, np.uint8))[0]
            env.close()
            return hashlib.sha256(obs.tobytes()).hexdigest()

        built_in = frame(melonds_hybrid_small_screen="Top")
        declared = frame(melonds_hybrid_small_screen="Bottom")
        print(declared != built_in, frame() == built_in)
        """,
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), ds_game],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == ["True", "True"], result.stderr
