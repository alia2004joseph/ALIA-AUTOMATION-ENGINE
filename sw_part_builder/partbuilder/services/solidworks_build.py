from ..backends import solidworks
from ..core.validate import segment_and_flatten_blueprint


def build_part_in_solidworks(part, expected_volumes, raster_source=None, log=None):
    if raster_source:
        blueprint_report = segment_and_flatten_blueprint(raster_source)
        if blueprint_report["status"] != "ok":
            if log is not None:
                log(f"⚠️ Validation Warning: {blueprint_report['note']}")
            return None
        if log is not None:
            log(
                "[ALIA ENGINE]: Pre-flight Input Diagnosis Checked. "
                f"Snapped {len(blueprint_report['features'])} lines to "
                "90-degree orthogonal constraints."
            )
    elif log is not None:
        log(
            "[ALIA ENGINE]: No raster blueprint source is attached; "
            "using the validated feature tree."
        )

    with solidworks.com_thread():
        builder = solidworks.SolidWorksBuilder(log=log)
        if log is not None:
            log("[COM CONNECT]: Starting SolidWorks connection and feature build...")
        builder.connect()
        builder.app.UserControlBackground = True
        builder.call(
            "SetUserPreferenceToggle(192)",
            builder.app.SetUserPreferenceToggle,
            192,
            True,
        )
        return builder.build(part, expected_volumes)