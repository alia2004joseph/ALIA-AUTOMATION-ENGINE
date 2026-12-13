import pytest


def test_backend_imports_without_solidworks():
    from partbuilder.backends import solidworks
    assert isinstance(solidworks.AVAILABLE, bool)


def test_volume_tolerance_helper():
    from partbuilder.backends.solidworks import _close
    assert _close(100000.0, 100400.0)
    assert not _close(100000.0, 110000.0)


def test_feature_type_name_supports_method_and_string_property():
    from partbuilder.backends.solidworks import SolidWorksBuilder

    class MethodFeature:
        def GetTypeName2(self):
            return "RefPlane"

    class PropertyFeature:
        GetTypeName2 = "ProfileFeature"

    assert SolidWorksBuilder._feature_type_name(MethodFeature()) == "RefPlane"
    assert SolidWorksBuilder._feature_type_name(PropertyFeature()) == "ProfileFeature"


def test_build_order_groups_bosses_before_cuts_and_modifiers():
    from partbuilder.backends.solidworks import _ordered_build_features
    from partbuilder.core.model import EdgeModifier, Extrude, Rect, Sketch

    sketch = Sketch(name="Profile", entities=[Rect()])
    boss = Extrude(name="Boss", sketch="Profile", operation="boss")
    cut = Extrude(name="Cut", sketch="Profile", operation="cut")
    fillet = EdgeModifier(
        name="Fillet", feature_target="Boss", modifier_type="fillet",
        radius_mm=1, target_edges=["ZWRnZS1yZWY="],
    )

    assert _ordered_build_features([sketch, cut, fillet, boss]) == [
        sketch, boss, cut, fillet,
    ]


def test_build_dxf_binds_recipe_geometry_and_preserves_explicit_depths(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    from ezdxf import units
    from partbuilder.backends.solidworks import SolidWorksBuilder

    drawing = ezdxf.new()
    drawing.units = units.MM
    modelspace = drawing.modelspace()
    modelspace.add_lwpolyline(
        [(0, 0), (60, 0), (60, 40), (0, 40)], close=True,
    )
    modelspace.add_circle((20, 20), radius=5)
    dxf_path = tmp_path / "part.dxf"
    drawing.saveas(dxf_path)

    recipe = {
        "name": "PartFromDXF",
        "features": [
            {
                "type": "sketch", "name": "BaseProfile",
                "dxf_geometry_id": "profile-0001",
            },
            {
                "type": "extrude", "name": "Base", "sketch": "BaseProfile",
                "operation": "boss", "depth": 18,
            },
            {
                "type": "sketch", "name": "HoleProfile",
                "dxf_geometry_id": "profile-0002",
            },
            {
                "type": "extrude", "name": "Hole", "sketch": "HoleProfile",
                "operation": "cut", "end": "through_all", "depth": 0,
            },
        ],
    }
    builder = SolidWorksBuilder()
    builder.build_part = lambda part, expected=None: (part, expected)

    built, expected = builder.build_dxf(str(dxf_path), recipe)

    assert expected is None
    assert built.features[1].depth == 18
    assert built.features[1].operation == "boss"
    assert built.features[3].operation == "cut"
    assert built.features[0].entities[0] == Rect(
        cx=30, cy=20, width=60, height=40,
    )
    assert built.features[2].entities[0] == Circle(
        cx=20, cy=20, diameter=10,
    )
    assert "dxf_geometry_id" not in built.features[0].to_dict()


@pytest.mark.parametrize(
    ("direction", "expected_api_direction"),
    [("one", True), ("reverse", False)],
)
def test_feature_cut4_arguments_select_profile_and_map_direction(
    direction, expected_api_direction,
):
    from partbuilder.backends.solidworks import SolidWorksBuilder
    from partbuilder.core.model import Extrude

    events = []
    feature = type("Feature", (), {})()

    class SketchFeature:
        def Select2(self, append, mark):
            events.append(("select", append, mark))
            return True

    class FeatureManager:
        def FeatureCut4(self, *args):
            events.append(("FeatureCut4", args))
            return feature

    class Model:
        def __init__(self):
            self.FeatureManager = FeatureManager()

        def ClearSelection2(self, clear):
            events.append(("clear", clear))

    messages = []
    builder = SolidWorksBuilder(log=messages.append)
    builder.model = Model()
    result = builder._create_extrude(
        Extrude(
            name="Cut",
            sketch="CutSketch",
            operation="cut",
            end="through_all",
            depth=0.0,
            direction=direction,
        ),
        SketchFeature(),
        flip=False,
    )

    assert result is feature
    assert [event[0] for event in events] == ["clear", "select", "FeatureCut4"]
    args = events[-1][1]
    assert len(args) == 27
    assert args[:7] == (
        True, False, expected_api_direction, 1, 0, 0.0, 0.0,
    )
    assert args[7:18] == (
        False, False, False, False, 0.0, 0.0,
        False, False, False, False, False,
    )
    assert args[18:] == (
        False, True, False, False, False, 0, 0.0, False, False,
    )
    assert any("depth=0 m" in message for message in messages)
    assert any("sketch selected=True" in message for message in messages)
    assert any("returned feature=True" in message for message in messages)


def test_feature_cut4_none_return_has_actionable_diagnostic():
    from partbuilder.backends.solidworks import SWError, SolidWorksBuilder
    from partbuilder.core.model import Extrude

    class SketchFeature:
        def Select2(self, append, mark):
            return True

    class FeatureManager:
        def FeatureCut4(self, *args):
            return None

    class Model:
        def __init__(self):
            self.FeatureManager = FeatureManager()

        def ClearSelection2(self, clear):
            pass

    builder = SolidWorksBuilder()
    builder.model = Model()
    with pytest.raises(SWError, match="FeatureCut4 returned no feature.*sketch selected=True"):
        builder._create_extrude(
            Extrude(
                name="Cut",
                sketch="CutSketch",
                operation="cut",
                end="through_all",
                depth=0.0,
            ),
            SketchFeature(),
            flip=False,
        )


def test_feature_cut4_converts_blind_depth_from_mm_to_meters():
    from partbuilder.backends.solidworks import SolidWorksBuilder
    from partbuilder.core.model import Extrude

    calls = []

    class SketchFeature:
        def Select2(self, append, mark):
            return True

    class FeatureManager:
        def FeatureCut4(self, *args):
            calls.append(args)
            return type("Feature", (), {})()

    class Model:
        def __init__(self):
            self.FeatureManager = FeatureManager()

        def ClearSelection2(self, clear):
            pass

    builder = SolidWorksBuilder()
    builder.model = Model()
    builder._create_extrude(
        Extrude(
            name="BlindCut",
            sketch="CutSketch",
            operation="cut",
            end="blind",
            depth=25.0,
        ),
        SketchFeature(),
        flip=False,
    )

    assert calls[0][3:7] == (0, 0, 0.025, 0.0)


def test_symmetric_through_all_cut_uses_double_ended_api_mapping():
    from partbuilder.backends.solidworks import SolidWorksBuilder
    from partbuilder.core.model import Extrude

    calls = []

    class SketchFeature:
        def Select2(self, append, mark):
            return True

    class FeatureManager:
        def FeatureCut4(self, *args):
            calls.append(args)
            return type("Feature", (), {})()

    class Model:
        def __init__(self):
            self.FeatureManager = FeatureManager()

        def ClearSelection2(self, clear):
            pass

    builder = SolidWorksBuilder()
    builder.model = Model()
    builder._create_extrude(
        Extrude(
            name="MountingHoles",
            sketch="MountingHoles",
            operation="cut",
            end="through_all",
            depth=10.0,
            direction="symmetric",
        ),
        SketchFeature(),
        flip=False,
    )

    args = calls[0]
    assert len(args) == 27
    assert args[:7] == (False, False, False, 1, 1, 0.01, 0.01)


def test_connect_prefers_late_bound_dynamic_dispatch_and_logs_revision(monkeypatch):
    import types
    from partbuilder.backends import solidworks

    calls = []

    class FakeApp:
        Visible = False

        def RevisionNumber(self):
            return "32.1.0"

    def fake_dynamic_dispatch(prog_id):
        calls.append(("dynamic", prog_id))
        return FakeApp()

    def forbidden_ensure_dispatch(prog_id):
        raise AssertionError("EnsureDispatch should not be called by connect()")

    fake_win32 = types.SimpleNamespace(
        client=types.SimpleNamespace(
            dynamic=types.SimpleNamespace(Dispatch=fake_dynamic_dispatch),
            gencache=types.SimpleNamespace(EnsureDispatch=forbidden_ensure_dispatch),
            Dispatch=lambda prog_id: FakeApp(),
            VARIANT=lambda vt, val: ("VARIANT", vt, val),
        )
    )
    monkeypatch.setattr(solidworks, "AVAILABLE", True)
    monkeypatch.setattr(solidworks, "win32com", fake_win32, raising=False)

    messages = []
    builder = solidworks.SolidWorksBuilder(log=messages.append)
    app = builder.connect("SldWorks.Application.32")

    assert app.Visible is True
    assert calls == [("dynamic", "SldWorks.Application.32")]
    assert any("revision 32.1.0" in m for m in messages)


def test_select_plane_fallback_handles_property_and_method_get_next_feature():
    from partbuilder.backends.solidworks import SolidWorksBuilder

    selected = []

    class FakeFeature:
        def __init__(self, type_name, name, nxt=None, prop_next=False):
            self.GetTypeName2 = type_name
            self.name = name
            if prop_next:
                self.GetNextFeature = nxt
            else:
                self._nxt = nxt

        def GetNextFeature(self):
            return getattr(self, "_nxt", None)

        def Select2(self, append, mark):
            selected.append((self.name, append, mark))
            return True

    right_plane = FakeFeature("RefPlane", "Plane3")
    top_plane = FakeFeature("RefPlane", "Plane2", nxt=right_plane, prop_next=True)
    front_plane = FakeFeature("RefPlane", "Plane1", nxt=top_plane)
    origin = FakeFeature("OriginProfileFeature", "Origin", nxt=front_plane)

    class FakeModel:
        class Extension:
            @staticmethod
            def SelectByID2(*args):
                return False

        @staticmethod
        def ClearSelection2(clear):
            pass

        @staticmethod
        def FirstFeature():
            return origin

    builder = SolidWorksBuilder()
    builder.model = FakeModel()
    builder._select_plane("Right")

    assert selected == [("Plane3", False, 0)]


def test_fillet_and_weldment_marshal_variants_when_com_available(monkeypatch):
    import types
    from partbuilder.backends import solidworks
    from partbuilder.core.model import WeldmentMember

    monkeypatch.setattr(solidworks, "AVAILABLE", True)
    monkeypatch.setattr(
        solidworks,
        "pythoncom",
        types.SimpleNamespace(VT_EMPTY=0, VT_DISPATCH=9, VT_ARRAY=0x2000, com_error=Exception),
        raising=False,
    )
    monkeypatch.setattr(
        solidworks,
        "win32com",
        types.SimpleNamespace(
            client=types.SimpleNamespace(
                VARIANT=lambda vt, val: ("VARIANT", vt, val),
            )
        ),
        raising=False,
    )

    fillet_calls = []
    weldment_calls = []

    class FakeGroup:
        Segments = None
        ApplyCornerTreatment = False
        CornerTreatmentType = None

    group_obj = FakeGroup()

    class FakeFeature:
        Name = ""

    class FakeEdge:
        def Select4(self, append, data):
            return True

    class FakeModel:
        class SelectionManager:
            @staticmethod
            def CreateSelectData():
                return object()

        class Extension:
            @staticmethod
            def GetObjectByPersistReference3(raw):
                return (FakeEdge(), 0)

        class FeatureManager:
            @staticmethod
            def FeatureFillet3(*args):
                fillet_calls.append(args)
                return FakeFeature()

            @staticmethod
            def CreateStructuralMemberGroup():
                return group_obj

            @staticmethod
            def InsertStructuralWeldment5(*args):
                weldment_calls.append(args)
                return FakeFeature()

        @staticmethod
        def ClearSelection2(clear):
            pass

    builder = solidworks.SolidWorksBuilder()
    builder.model = FakeModel()
    builder._sketch3d_segments["Sk3D"] = ["seg1", "seg2"]

    builder._apply_fillet("Fillet1", 2.0, ["ZWRnZS0x"])
    builder._create_weldment(
        WeldmentMember(
            name="Beam1",
            sketch_3d_name="Sk3D",
            profile_path="pipe.sldlfp",
            corner_treatment=1,
        )
    )

    assert len(fillet_calls) == 1
    assert all(arg == ("VARIANT", 0, None) for arg in fillet_calls[0][7:])
    assert group_obj.Segments == ("VARIANT", 0x2000 | 9, ["seg1", "seg2"])
    assert weldment_calls[0][3] == ("VARIANT", 0x2000 | 9, [group_obj])

