"""Tests de la fusion des réglages : défauts < gestures.yaml < local.yaml < ligne de commande."""

import pytest
import yaml

from airdesk.config import (
    CameraConfig,
    ZoneConfig,
    apply_cli_overrides,
    apply_hand_override,
    load_config,
    merge_settings,
    read_yaml,
    save_camera_settings,
    save_local_section,
    save_zone,
)


def write_yaml(path, data):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f)
    return path


# --- merge_settings ---------------------------------------------------------------------------


def test_merge_overrides_only_the_given_keys():
    base = {"pinch": {"enter": 0.25, "exit": 0.40}}
    override = {"pinch": {"enter": 0.20}}
    assert merge_settings(base, override) == {"pinch": {"enter": 0.20, "exit": 0.40}}


def test_merge_adds_a_section_absent_from_base():
    merged = merge_settings({"pinch": {"enter": 0.25}}, {"camera": {"index": 1}})
    assert merged == {"pinch": {"enter": 0.25}, "camera": {"index": 1}}


def test_merge_does_not_modify_its_inputs():
    base = {"pinch": {"enter": 0.25}}
    override = {"pinch": {"enter": 0.20}}
    merge_settings(base, override)
    assert base == {"pinch": {"enter": 0.25}}


def test_merge_accepts_an_empty_section():
    """En YAML, « camera: » sans rien dessous donne None : ça ne doit pas planter."""
    assert merge_settings({"camera": None}, {"camera": {"index": 2}}) == {"camera": {"index": 2}}


# --- load_config ------------------------------------------------------------------------------


def test_defaults_when_no_file_exists(tmp_path):
    cfg = load_config(tmp_path / "absent.yaml", local_path=tmp_path / "absent_local.yaml")
    assert cfg.camera == CameraConfig()
    assert cfg.pinch.click_max_ms == 300


def test_local_file_overrides_gestures_file(tmp_path):
    gestures = write_yaml(tmp_path / "gestures.yaml", {"pinch": {"enter": 0.25, "exit": 0.40}})
    local = write_yaml(
        tmp_path / "local.yaml",
        {"pinch": {"enter": 0.20}, "camera": {"index": 1, "backend": "dshow"}},
    )
    cfg = load_config(gestures, local_path=local)
    assert cfg.pinch.enter == 0.20  # surchargé par local.yaml
    assert cfg.pinch.exit == 0.40  # conservé depuis gestures.yaml
    assert cfg.camera.index == 1
    assert cfg.camera.backend == "dshow"
    assert cfg.camera.width == 1280  # valeur par défaut


def test_local_file_can_be_ignored(tmp_path):
    local = write_yaml(tmp_path / "local.yaml", {"camera": {"index": 3}})
    cfg = load_config(tmp_path / "absent.yaml", local_path=None)
    assert cfg.camera.index == 0
    assert local.exists()


# --- Ligne de commande ------------------------------------------------------------------------


def test_cli_options_override_files():
    from_files = CameraConfig(index=1, backend="dshow", width=640, height=480)
    result = apply_cli_overrides(from_files, index=2, width=1280)
    assert result == CameraConfig(index=2, backend="dshow", width=1280, height=480)


def test_cli_options_not_given_keep_file_values():
    from_files = CameraConfig(index=1, backend="dshow", width=640, height=480)
    assert apply_cli_overrides(from_files) == from_files


def test_full_priority_chain(tmp_path):
    """Défaut 1280x720 < local.yaml (index 1, 640x480) < ligne de commande (--camera 0)."""
    local = write_yaml(
        tmp_path / "local.yaml", {"camera": {"index": 1, "width": 640, "height": 480}}
    )
    cfg = load_config(tmp_path / "absent.yaml", local_path=local)
    camera = apply_cli_overrides(cfg.camera, index=0)
    assert camera == CameraConfig(index=0, backend="auto", width=640, height=480)


# --- save_camera_settings ---------------------------------------------------------------------


def test_save_creates_the_local_file(tmp_path):
    path = tmp_path / "config" / "local.yaml"
    save_camera_settings(path, 1, "dshow", 640, 480)
    cfg = load_config(tmp_path / "absent.yaml", local_path=path)
    assert cfg.camera == CameraConfig(index=1, backend="dshow", width=640, height=480)


def test_save_zone_keeps_the_other_pointer_keys(tmp_path):
    path = write_yaml(tmp_path / "local.yaml", {"pointer": {"mode": "relative"},
                                                "camera": {"index": 1}})
    save_zone(path, ZoneConfig(left=0.1, right=0.8, top=0.3, bottom=0.9))
    raw = read_yaml(path)
    assert raw["pointer"]["mode"] == "relative"  # conservé
    assert raw["pointer"]["zone"] == {"left": 0.1, "right": 0.8, "top": 0.3, "bottom": 0.9}
    assert raw["camera"] == {"index": 1}
    cfg = load_config(tmp_path / "absent.yaml", local_path=path)
    assert cfg.pointer.zone == ZoneConfig(left=0.1, right=0.8, top=0.3, bottom=0.9)


def test_save_local_section_merges_keys(tmp_path):
    path = write_yaml(tmp_path / "local.yaml", {"pinch": {"enter": 0.2, "exit": 0.4}})
    save_local_section(path, "pinch", {"enter": 0.22})
    assert read_yaml(path)["pinch"] == {"enter": 0.22, "exit": 0.4}


def test_save_keeps_the_other_sections(tmp_path):
    path = write_yaml(
        tmp_path / "local.yaml", {"pinch": {"enter": 0.2}, "camera": {"index": 0}}
    )
    save_camera_settings(path, 1, "dshow", 640, 480)
    raw = read_yaml(path)
    assert raw["pinch"] == {"enter": 0.2}
    assert raw["camera"] == {"index": 1, "backend": "dshow", "width": 640, "height": 480}


# --- Main dominante : --hand > local.yaml > gestures.yaml ----------------------------------------


def test_hand_preference_priority(tmp_path):
    main = write_yaml(tmp_path / "gestures.yaml", {"hand": {"preferred": "right"}})
    local = write_yaml(tmp_path / "local.yaml", {"hand": {"preferred": "left"}})
    from_files = load_config(main, local_path=local).hand
    assert from_files.preferred == "left"  # local.yaml prime sur gestures.yaml
    assert apply_hand_override(from_files, "right").preferred == "right"  # --hand prime
    assert apply_hand_override(from_files, None).preferred == "left"  # option non donnée


def test_unknown_hand_is_rejected_in_french():
    with pytest.raises(ValueError, match="Main inconnue"):
        apply_hand_override(load_config(local_path=None).hand, "both")


# --- Réglages supprimés (vocabulaire à trois pincements) ----------------------------------------


def test_removed_settings_in_an_old_local_yaml_are_ignored_with_a_warning(tmp_path, capsys):
    main = write_yaml(tmp_path / "gestures.yaml", {"pinch": {"enter": 0.25}})
    local = write_yaml(tmp_path / "local.yaml",
                       {"pinch": {"click_mode": "press", "drag_threshold": 0.15,
                                  "drag_catchup_ms": 100, "enter": 0.22}})
    pinch = load_config(main, local_path=local).pinch
    assert pinch.enter == 0.22
    assert "click_mode" in capsys.readouterr().out


def test_a_typo_in_a_setting_is_still_an_error(tmp_path):
    main = write_yaml(tmp_path / "gestures.yaml", {"pinch": {"entre": 0.25}})
    with pytest.raises(TypeError):
        load_config(main, local_path=None)


def test_project_long_press_is_shorter_than_the_held_pinches():
    """Log 2026-12-22_16-07-43 : clics brefs jusqu'à 250 ms, pincements tenus de 1 000 ms ou
    plus : long_press_ms entre les deux."""
    assert 250 < load_config(local_path=None).pinch.long_press_ms < 1000


# --- Défilement (section scroll) ----------------------------------------------------------------


def test_scroll_section_is_read_and_merged(tmp_path):
    main = write_yaml(tmp_path / "gestures.yaml", {"scroll": {"gain": 6.0, "natural": True}})
    local = write_yaml(tmp_path / "local.yaml", {"scroll": {"natural": False}})
    scroll = load_config(main, local_path=local).scroll
    assert scroll.gain == 6.0
    assert scroll.natural is False


def test_project_scroll_settings_are_valid():
    scroll = load_config(local_path=None).scroll
    assert scroll.enabled
    assert scroll.freeze_cursor is False  # le curseur suit toujours la main
    assert scroll.gain_horizontal == pytest.approx(1.5 * scroll.gain)
    assert scroll.post_exit_block_ms == 400
    assert scroll.vertical_output == "wheel"  # vertical à la molette
    assert scroll.horizontal_output == "arrows"  # horizontal aux flèches (PowerPoint, Canva)
    assert scroll.arrow_step == 0.25
    assert scroll.exit_cursor == "absorb"
    assert scroll.dead_zone < scroll.axis_lock_distance


@pytest.mark.parametrize("settings, message", [
    ({"gain": -1}, "scroll.gain"),
    ({"enter_frames": 0}, "enter_frames"),
    ({"dead_zone": 0.2, "axis_lock_distance": 0.15}, "dead_zone"),
    ({"exit_cursor": "glisse"}, "exit_cursor"),
    ({"absorb_ratio": 1.5}, "absorb_ratio"),
    ({"gain_horizontal": -1}, "gain_horizontal"),
    ({"horizontal_output": "souris"}, "horizontal_output"),
    ({"vertical_output": "clavier"}, "vertical_output"),
    ({"arrow_step": 0}, "arrow_step"),
    ({"post_exit_block_ms": -10}, "post_exit_block_ms"),
])
def test_invalid_scroll_settings_are_rejected_in_french(tmp_path, settings, message):
    main = write_yaml(tmp_path / "gestures.yaml", {"scroll": settings})
    with pytest.raises(ValueError, match=message):
        load_config(main, local_path=None)
def test_removed_joystick_settings_are_ignored_with_a_warning(tmp_path, capsys):
    """Mode joystick abandonné (2026-12-22) : un ancien local.yaml qui en contient les
    réglages ne fait pas planter AirDesk, il prévient."""
    main = write_yaml(tmp_path / "gestures.yaml", {"scroll": {"gain": 6.0}})
    local = write_yaml(tmp_path / "local.yaml",
                       {"scroll": {"mode": "joystick", "joystick_gain": 40,
                                   "joystick_dead_zone": 0.06, "joystick_exponent": 1.5,
                                   "joystick_max_rate": 30, "natural": False}})
    scroll = load_config(main, local_path=local).scroll
    assert scroll.natural is False  # les autres réglages sont bien lus
    out = capsys.readouterr().out
    assert "scroll.mode ignoré" in out
    assert "scroll.joystick_gain ignoré" in out


def test_removed_settings_are_specific_to_their_section(tmp_path):
    """« mode » n'est supprimé que dans scroll : pointer.mode reste un vrai réglage."""
    main = write_yaml(tmp_path / "gestures.yaml", {"pointer": {"mode": "relative"}})
    assert load_config(main, local_path=None).pointer.mode == "relative"
