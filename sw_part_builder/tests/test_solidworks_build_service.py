from contextlib import contextmanager

from partbuilder.services import solidworks_build


def test_build_part_in_solidworks_runs_preflight_and_com_build(monkeypatch):
    events = []
    messages = []
    logger = messages.append
    part = object()
    expected_volumes = {"Boss": 120.0}
    build_report = object()

    class FakeApp:
        UserControlBackground = False

        def SetUserPreferenceToggle(self, preference, enabled):
            events.append(("preference", preference, enabled))

    class FakeBuilder:
        def __init__(self, log):
            assert log is logger
            self.app = FakeApp()

        def connect(self):
            events.append("connect")

        def call(self, name, callback, *args):
            assert name == "SetUserPreferenceToggle(192)"
            callback(*args)

        def build(self, received_part, received_volumes):
            assert received_part is part
            assert received_volumes == expected_volumes
            events.append("build")
            return build_report

    @contextmanager
    def fake_com_thread():
        events.append("com_enter")
        yield
        events.append("com_exit")

    def fake_preflight(source):
        assert source == "blueprint.png"
        return {"status": "ok", "features": [{}, {}]}

    monkeypatch.setattr(solidworks_build.solidworks, "com_thread", fake_com_thread)
    monkeypatch.setattr(
        solidworks_build.solidworks, "SolidWorksBuilder", FakeBuilder
    )
    monkeypatch.setattr(
        solidworks_build, "segment_and_flatten_blueprint", fake_preflight
    )

    result = solidworks_build.build_part_in_solidworks(
        part,
        expected_volumes,
        raster_source="blueprint.png",
        log=logger,
    )

    assert result is build_report
    assert events == [
        "com_enter",
        "connect",
        ("preference", 192, True),
        "build",
        "com_exit",
    ]
    assert any("Snapped 2 lines" in message for message in messages)


def test_build_part_in_solidworks_stops_on_failed_raster_preflight(monkeypatch):
    messages = []

    def failed_preflight(source):
        assert source == "blueprint.png"
        return {"status": "error", "note": "No usable geometry found."}

    def unexpected_backend_call(*args, **kwargs):
        raise AssertionError("SolidWorks must not start after failed preflight")

    monkeypatch.setattr(
        solidworks_build, "segment_and_flatten_blueprint", failed_preflight
    )
    monkeypatch.setattr(
        solidworks_build.solidworks, "com_thread", unexpected_backend_call
    )

    result = solidworks_build.build_part_in_solidworks(
        object(), {}, raster_source="blueprint.png", log=messages.append
    )

    assert result is None
    assert any("No usable geometry found." in message for message in messages)