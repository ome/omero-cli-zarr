#!/usr/bin/env python

#
# Copyright (C) 2025-2026 University of Dundee & Open Microscopy Environment.
# All rights reserved.
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

import json
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlsplit

from ome_zarr import OMEZarrMultiscale
import omero
import zarr
from numpy import dtype, finfo, iinfo
from omero.gateway import BlitzGateway, ImageWrapper, PixelsWrapper
from omero.model import ExternalInfoI, LengthI
from omero.model.enums import (
    PixelsTypecomplex,
    PixelsTypedouble,
    PixelsTypefloat,
    PixelsTypeint8,
    PixelsTypeint16,
    PixelsTypeint32,
    PixelsTypeuint8,
    PixelsTypeuint16,
    PixelsTypeuint32,
    UnitsLength,
)
from omero.rtypes import rbool, rdouble, rint, rlong, rstring, rtime
from zarr.api.synchronous import open_group

# TODO: support Zarr v3 - imports for get_omexml_bytes()
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.errors import ArrayNotFoundError, GroupNotFoundError

from .import_xml import full_import

PIXELS_TYPE = {
    "int8": PixelsTypeint8,
    "int16": PixelsTypeint16,
    "uint8": PixelsTypeuint8,
    "uint16": PixelsTypeuint16,
    "int32": PixelsTypeint32,
    "uint32": PixelsTypeuint32,
    "float_": PixelsTypefloat,
    "float8": PixelsTypefloat,
    "float16": PixelsTypefloat,
    "float32": PixelsTypefloat,
    "float64": PixelsTypedouble,
    "complex_": PixelsTypecomplex,
    "complex64": PixelsTypecomplex,
}

UL = sorted(UnitsLength._enumerators.values())

# zarr format (2 or 3) of the zarr being imported, set by determine_zarr_format()
# and used for all open_group / open_array calls. None: auto-detect
ZARR_FORMAT: Optional[int] = None


def get_omexml_bytes(store: zarr.storage.StoreLike) -> Optional[bytes]:
    # Zarr v3 get() is async. Need to sync to get the bytes
    rsp = store.get("OME/METADATA.ome.xml", prototype=default_buffer_prototype())
    result = sync(rsp)
    if result is None:
        return None
    return result.to_bytes()


def get_uri_name(uri: str) -> str:
    """
    Get the name from the uri path to determine the image or plate name.
    Everything from the last segment ending with ".zarr" (e.g. "Pos20.ome.zarr/0").
    Query parameters are ignored.
    """
    # trailing "/" so that ".zarr/" matches ".zarr" at the end of the path too
    path = urlsplit(uri).path.rstrip("/") + "/"
    head, ext, tail = path.rpartition(".zarr/")
    return (head.split("/")[-1] + ext + tail).rstrip("/")


def get_profile_endpoint(profile: str) -> Optional[str]:
    """Get the endpoint_url of a local AWS profile (None if not set)"""
    import botocore.session
    from botocore.exceptions import ProfileNotFound

    try:
        return (
            botocore.session.Session(profile=profile)
            .get_scoped_config()
            .get("endpoint_url")
        )
    except ProfileNotFound:
        raise ValueError(f"AWS profile '{profile}' not found")


def resolve_uri(
    uri: str,
    endpoint: Optional[str] = None,
    profile: Optional[str] = None,
    local_profile: Optional[str] = None,
    nosignrequest: bool = False,
    parseuri: bool = False,
) -> Tuple[str, Dict[str, Any], str, str]:
    """
    Resolve the input uri and options to (open_uri, storage_options,
    lsid_base, lsid_query): open_uri and storage_options are used to read the
    metadata locally, lsid_base and lsid_query make up the ExternalInfo lsid.
    """
    parsed_uri = urlsplit(uri)
    scheme = parsed_uri.scheme

    if scheme == "s3":
        if parseuri:
            raise ValueError("--parseuri cannot be used with an s3 URI")
        if bool(profile) == bool(nosignrequest):
            raise ValueError(
                "Exactly one of --profile or --nosignrequest is required "
                "for an s3 URI"
            )
        if local_profile and not profile:
            raise ValueError("--local-profile requires --profile")
        if not parsed_uri.netloc or not parsed_uri.path.strip("/") or parsed_uri.query:
            raise ValueError(
                "s3 URI must be s3://<bucket>/<key>. URI specified is: " + uri
            )
        if not endpoint:
            if nosignrequest:
                raise ValueError(
                    "--endpoint is required for an s3 URI with --nosignrequest"
                )
            lookup_profile = local_profile or profile
            endpoint = get_profile_endpoint(lookup_profile)
            if not endpoint:
                raise ValueError(
                    f"--endpoint is required (no endpoint_url found in AWS "
                    f"profile '{lookup_profile}')"
                )
            print(f"Using endpoint {endpoint} from AWS profile '{lookup_profile}'")
        if "://" not in endpoint:
            endpoint = "https://" + endpoint
        parsed_endpoint = urlsplit(endpoint)
        if parsed_endpoint.scheme != "https":
            raise ValueError(
                "endpoint must be https (omero-zarr-pixel-buffer always "
                "connects via https). Endpoint specified is: " + endpoint
            )
        open_uri = f"s3://{parsed_uri.netloc}{parsed_uri.path}"
        storage_options: Dict[str, Any] = {"client_kwargs": {"endpoint_url": endpoint}}
        if nosignrequest:
            storage_options["anon"] = True
            lsid_query = "anonymous=true"
        else:
            storage_options["profile"] = local_profile or profile
            lsid_query = f"profile={profile}"
        lsid_base = (
            f"s3://{parsed_endpoint.netloc}/{parsed_uri.netloc}{parsed_uri.path}"
        )
        return open_uri, storage_options, lsid_base, lsid_query

    if scheme in ("http", "https"):
        if endpoint:
            raise ValueError("--endpoint cannot be used with a http(s) URI")
        if profile:
            raise ValueError("--profile cannot be used with a http(s) URI")
        if local_profile:
            raise ValueError("--local-profile cannot be used with a http(s) URI")
        if nosignrequest:
            raise ValueError("--nosignrequest cannot be used with a http(s) URI")
        if parseuri:
            lsid_base = f"s3://{parsed_uri.netloc}{parsed_uri.path}"
            return uri, {}, lsid_base, "anonymous=true"
        return uri, {}, uri, ""

    # local path
    if endpoint or profile or local_profile or nosignrequest or parseuri:
        raise ValueError(
            "--endpoint, --profile, --local-profile, --nosignrequest and "
            "--parseuri cannot be used with a local path"
        )
    return uri, {}, uri, ""


def determine_zarr_format(store: zarr.storage.StoreLike, **kwargs: Any) -> None:
    """
    Determine the zarr format of the root group, trying zarr_format 3, then 2,
    and store it in ZARR_FORMAT (None if it can't be determined).
    An explicit format only requests the metadata keys of that format, unlike
    the auto-detection, which fails on S3 stores without ListBucket permission.
    """
    global ZARR_FORMAT
    ZARR_FORMAT = None
    for zarr_format in (3, 2):
        try:
            open_group(
                store=store,
                mode="r",
                zarr_format=zarr_format,
                use_consolidated=False,
                **kwargs,
            )
            ZARR_FORMAT = zarr_format
            break
        except (OSError, GroupNotFoundError):
            pass
    print("Zarr format:", ZARR_FORMAT or "unknown")


def zarr_format_args(group: bool = True) -> Dict[str, Any]:
    """
    open_group / open_array arguments for the determined ZARR_FORMAT.
    For groups use_consolidated=False: a v2 group open would also
    request .zmetadata, which is answered with 403 instead of 404 on S3
    stores without ListBucket permission.
    """
    if ZARR_FORMAT is None:
        return {}
    args: Dict[str, Any] = {"zarr_format": ZARR_FORMAT}
    if group:
        args["use_consolidated"] = False
    return args


def load_attrs(store: zarr.storage.StoreLike, path: Optional[str] = None) -> dict:
    """
    Load the attrs from the root group or path subgroup
    """
    root = open_group(store=store, mode="r", path=path, **zarr_format_args())
    attrs = root.attrs.asdict()
    if "ome" in attrs:
        attrs = attrs["ome"]
    return attrs


def get_unit_length(value: str) -> Optional[UnitsLength]:
    for unit in UL:
        if unit.name.lower() == value:
            return unit
    return None


def create_length(value: float, unit: Optional[str] = None) -> omero.model.LengthI:
    if unit:
        parsed = get_unit_length(unit)
        if parsed is not None:
            return LengthI(value, parsed)
    return LengthI(value, UnitsLength.PIXEL)


def set_pixel_size(pixels: PixelsWrapper, scale: dict, units: dict) -> None:
    if "x" in scale:
        pixels.setPhysicalSizeX(create_length(scale["x"], units.get("x")))
    if "y" in scale:
        pixels.setPhysicalSizeY(create_length(scale["y"], units.get("y")))
    if "z" in scale:
        pixels.setPhysicalSizeZ(create_length(scale["z"], units.get("z")))


def apply_image_metadata(
    conn: BlitzGateway,
    image: ImageWrapper,
    img_ms: OMEZarrMultiscale,
    kwargs: dict,
    image_path: Optional[str] = None,
    families: Optional[list] = None,
    models: Optional[list] = None,
) -> None:
    """
    Apply rendering settings, pixel size and external info from an
    OMEZarrMultiscale onto an already-existing OMERO Image.
    """
    img = img_ms.images[0]
    rnd_def = set_rendering_settings(
        conn, image.id, img_ms, img.data.dtype.name, families, models
    )
    if rnd_def is not None:
        conn.getUpdateService().saveAndReturnObject(rnd_def)
    set_pixel_size(image.getPrimaryPixels(), img.scale, img.axes_units or {})
    set_external_info(image._obj, kwargs, image_path)


def create_image(
    conn: BlitzGateway,
    store: zarr.storage.StoreLike,
    object_name: str,
    families: list,
    models: list,
    kwargs: dict,
    image_path: Optional[str] = None,
) -> omero.model.ImageI:
    """
    Create an Image/Pixels object
    """
    group = zarr.open_group(store=store, mode="r", path=image_path)
    img_ms = OMEZarrMultiscale.from_ome_zarr(group)
    array = img_ms.images[0].data

    omero_axes_types = ["time", "space", "channel"]

    size_t: int = 1
    size_c: int = 1
    size_z: int = 1
    size_y: int = 1
    size_x: int = 1

    for idx, ax in enumerate(img_ms.images[0].axes):
        ax_type = img_ms.images[0].axes_types[ax]
        ax_name = img_ms.images[0].axes[idx]
        if ax_type not in omero_axes_types:
            raise ValueError(f"Unexpected axis type: {ax_type}")
        if ax_type == "time":
            size_t = int(array.shape[idx])
        if ax_type == "channel":
            size_c = int(array.shape[idx])
        if ax_type == "space":
            if ax_name == "x":
                size_x = int(array.shape[idx])
            if ax_name == "y":
                size_y = int(array.shape[idx])
            if ax_name == "z":
                size_z = int(array.shape[idx])

    query_service = conn.getQueryService()
    pixels_service = conn.getPixelsService()
    omero_pixels_type = query_service.findByQuery(
        "from PixelsType as p where p.value='%s'" % PIXELS_TYPE[array.dtype.name], None
    )
    iid = pixels_service.createImage(
        size_x,
        size_y,
        size_z,
        size_t,
        list(range(size_c)),
        omero_pixels_type,
        object_name,
        "",
        conn.SERVICE_OPTS,
    )
    iid = iid.getValue()

    image = conn.getObject("Image", iid)
    apply_image_metadata(conn, image, img_ms, kwargs, image_path, families, models)

    return image._obj


def hex_to_rgba(hex_color: str) -> list:
    """
    Converts a hex color code to an RGB array.
    """
    if len(hex_color) == 3:
        hex_color = hex_color[0] * 2 + hex_color[1] * 2 + hex_color[2] * 2
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return [r, g, b]


def get_channels(omero_info: dict) -> list:
    """
    Find the name of the channels if specified
    """
    channel_names = []
    if omero_info is None:
        return channel_names
    for index, entry in enumerate(omero_info.get("channels", [])):
        channel_names.append(entry.get("label", index))
    return channel_names


def set_channel_names(conn: BlitzGateway, iid: int, omero_attrs: dict) -> None:
    channel_names = get_channels(omero_attrs)
    nameDict = {i + 1: name for i, name in enumerate(channel_names)}
    conn.setChannelNames("Image", [iid], nameDict)


def set_rendering_settings(
    conn: BlitzGateway,
    iid: int,
    img_ms: OMEZarrMultiscale,
    pixels_type: str,
    families: Optional[list] = None,
    models: Optional[list] = None,
) -> Optional[omero.model.RenderingDefI]:
    """
    Extract the rendering settings and the channels information
    """
    if hasattr(img_ms, "omero") and img_ms.omero is not None:
        omero_info = img_ms.omero.model_dump()
    else:
        return None

    set_channel_names(conn, iid, omero_info)

    if families is None:
        families = load_families(conn)
    if models is None:
        models = load_models(conn)

    image = conn.getObject("Image", iid)
    pixels_id = image.getPrimaryPixels().getId()

    if omero_info is None:
        return None
    rdefs = omero_info.get("rdefs", None)
    if rdefs is None:
        rdefs = dict()
    rnd_def = omero.model.RenderingDefI()
    rnd_def.version = rint(0)
    rnd_def.defaultZ = rint(rdefs.get("defaultZ", 0))
    rnd_def.defaultT = rint(rdefs.get("defaultT", 0))
    value = rdefs.get("model", "rgb")
    if value == "color":
        value = "rgb"
    ref_model = None
    for m in models:
        mv = m.getValue()._val
        if mv == "rgb":
            ref_model = m
        if mv == value:
            rnd_def.model = m
    if rnd_def.model is None:
        rnd_def.model = ref_model

    q_def = omero.model.QuantumDefI()
    q_def.cdStart = rint(0)
    q_def.cdEnd = rint(255)
    # Flag to select a 8-bit depth (<i>=2^8-1</i>) output interval
    q_def.bitResolution = rint(255)
    rnd_def.quantization = q_def
    rnd_def.pixels = omero.model.PixelsI(pixels_id, False)

    if pixels_type.startswith("float"):
        pixels_min = finfo(pixels_type).min
        pixels_max = finfo(pixels_type).max
    else:
        pixels_min = iinfo(pixels_type).min
        pixels_max = iinfo(pixels_type).max
    for entry in omero_info.get("channels", []):
        cb = omero.model.ChannelBindingI()
        rnd_def.addChannelBinding(cb)
        cb.coefficient = rdouble(entry.get("coefficient", 1.0))
        cb.active = rbool(entry.get("active", False))
        value = entry.get("family", "linear")
        ref_family = None
        for f in families:
            fv = f.getValue()._val
            if fv == "linear":
                ref_family = f
            if fv == value:
                cb.family = f
        if cb.family is None:
            cb.family = ref_family

        # convert color to rgba
        rgb = hex_to_rgba(
            entry.get("color", "000000").lstrip("#")
        )  # default to black is no color set
        cb.red = rint(rgb[0])
        cb.green = rint(rgb[1])
        cb.blue = rint(rgb[2])
        cb.alpha = rint(255)
        cb.noiseReduction = rbool(False)

        window = entry.get("window", {})
        try:
            cb.inputStart = rdouble(float(window.get("start", pixels_min)))
        except TypeError:
            cb.inputStart = rdouble(pixels_min)
        try:
            cb.inputEnd = rdouble(float(window.get("end", pixels_max)))
        except TypeError:
            cb.inputEnd = rdouble(pixels_max)
        inverted = entry.get("inverted", False)
        if inverted:  # add codomain
            ric = omero.model.ReverseIntensityContextI()
            ric.reverse = rbool(inverted)
            cb.addCodomainMapContext(ric)
    return rnd_def


def load_families(conn: BlitzGateway) -> list:
    ctx = {"omero.group": "-1"}
    return conn.getQueryService().findAllByQuery("select f from Family as f", None, ctx)


def load_models(conn: BlitzGateway) -> list:
    ctx = {"omero.group": "-1"}
    return conn.getQueryService().findAllByQuery(
        "select f from RenderingModel as f", None, ctx
    )


def import_image(
    conn: BlitzGateway,
    store: zarr.storage.StoreLike,
    kwargs: dict,
    img_attrs: Optional[dict] = None,
    image_path: Optional[str] = None,
) -> tuple:
    """
    Create the ome.zarr image in OMERO.
    """

    update_service = conn.getUpdateService()
    families = load_families(conn)
    models = load_models(conn)

    if img_attrs is None:
        img_attrs = load_attrs(store, image_path)
    if kwargs and kwargs.get("name"):
        image_name = kwargs["name"]
    elif "name" in img_attrs:
        image_name = img_attrs["name"]
    else:
        image_name = get_uri_name(kwargs.get("uri", ""))
        if image_path is not None:
            image_name = f"{image_name} [{image_path}]"
    image = create_image(
        conn,
        store,
        image_name,
        families,
        models,
        kwargs=kwargs,
        image_path=image_path,
    )
    update_service.saveAndReturnObject(image)

    print("Created Image", image.id.val)
    return image


def determine_naming(values: list[dict]) -> str:
    """
    Determine the name of columns or rows of a plate
    """
    if len(values) > 0:
        value = values[0]["name"]
        if value.isdigit():
            return "number"
    return "letter"


def create_plate_acquisition(pa: dict) -> omero.model.PlateAcquisitionI:
    """
    Create a plate acquisition object
    """
    plate_acquisition = omero.model.PlateAcquisitionI()
    if pa.get("name"):
        plate_acquisition.name = rstring(pa.get("name"))
    else:
        plate_acquisition.name = rstring(pa.get("id"))
    if pa.get("maximumfieldcount"):
        plate_acquisition.maximumFieldCount = rint(pa.get("maximumfieldcount"))
    if pa.get("starttime"):
        plate_acquisition.startTime = rtime(pa.get("starttime"))
    if pa.get("endtime"):
        plate_acquisition.endTime = rtime(pa.get("endtime"))
    return plate_acquisition


def import_plate(
    conn: BlitzGateway, store: zarr.storage.StoreLike, attrs: dict, kwargs: dict
) -> omero.model.PlateI:
    """
    Create a plate in OMERO
    """

    plate_attrs = attrs["plate"]

    object_name = kwargs.get("name", None)
    if object_name is None:
        object_name = plate_attrs.get("name", None)
    if object_name is None:
        object_name = get_uri_name(kwargs["uri"]).split(".")[0]

    update_service = conn.getUpdateService()
    families = load_families(conn)
    models = load_models(conn)

    # Create a plate
    plate = omero.model.PlateI()
    plate.name = rstring(object_name)
    plate.columnNamingConvention = rstring(determine_naming(plate_attrs["columns"]))
    plate.rowNamingConvention = rstring(determine_naming(plate_attrs["rows"]))
    plate.rows = rint(len(plate_attrs["rows"]))
    plate.columns = rint(len(plate_attrs["columns"]))

    acquisitions = plate_attrs.get("acquisitions")
    plate_acquisitions = {}
    if acquisitions is not None and len(acquisitions) > 1:
        for pa in acquisitions:
            plate_acquisition = create_plate_acquisition(pa)
            plate.addPlateAcquisition(plate_acquisition)

    plate = update_service.saveAndReturnObject(plate)
    print("Plate created with id:", plate.id.val)

    # load the new plate acquisitions and map them to the original IDs
    if acquisitions is not None and len(acquisitions) > 1:
        pwrapper = conn.getObject("Plate", plate.id.val)
        pas = list(pwrapper.listPlateAcquisitions())
        for pa, saved in zip(acquisitions, pas):
            plate_acquisitions[pa["id"]] = saved.id
        print("plate_acquisitions", plate_acquisitions)

    # for bug in omero-cli-zarr - need to handle dupliate Wells!
    well_paths = []

    well_count = len(plate_attrs["wells"])
    for well_index, well_attrs in enumerate(plate_attrs["wells"]):
        images_to_save = []
        # read metadata
        row_index = well_attrs["rowIndex"]
        column_index = well_attrs["columnIndex"]
        well_path = well_attrs["path"]
        if well_path in well_paths:
            continue
        else:
            well_paths.append(well_path)
        print("well_path", well_path, f"({well_index}/{well_count})")
        # create OMERO object
        well = omero.model.WellI()
        well.plate = omero.model.PlateI(plate.getId(), False)
        well.column = rint(column_index)
        well.row = rint(row_index)

        well_attrs = load_attrs(store, well_path)
        well_samples_attrs = well_attrs["well"]["images"]

        for sample_attrs in well_samples_attrs:
            image_path = f"{well_path}/{sample_attrs['path']}/"

            img_attrs = load_attrs(store, image_path)
            image_name = img_attrs.get("name", f"{well_path}/{sample_attrs['path']}")

            image = create_image(
                conn, store, image_name, families, models, kwargs, image_path
            )

            images_to_save.append(image)
            # Link well sample and plate acquisition
            ws = omero.model.WellSampleI()
            if "acquisition" in sample_attrs:
                acquisition_id = sample_attrs["acquisition"]
                pa_id = plate_acquisitions.get(acquisition_id)
                if pa_id is not None:
                    ws.plateAcquisition = omero.model.PlateAcquisitionI(pa_id, False)
            ws.image = omero.model.ImageI(image.id.val, False)
            ws.well = well
            well.addWellSample(ws)

        # Save each Well and Images as we go...
        update_service.saveObject(well)
        update_service.saveAndReturnArray(images_to_save)

    print("Plate created with id:", plate.id.val)
    return plate


def set_external_info(
    image: omero.model.ImageI,
    kwargs: dict,
    image_path: Optional[str] = None,
) -> None:
    """
    Create the external info and link it to the image
    """
    extinfo = ExternalInfoI()
    # non-nullable properties
    setattr(extinfo, "entityId", rlong(3))
    setattr(extinfo, "entityType", rstring("com.glencoesoftware.ngff:multiscales"))

    lsid = kwargs.get("lsid_base", kwargs.get("uri", "")).rstrip("/")
    if image_path:
        lsid = lsid + "/" + image_path
    # omero-zarr-pixel-buffer s3 - need to remove potential trailing slash
    lsid = lsid.rstrip("/")
    lsid_query = kwargs.get("lsid_query", "")
    if lsid_query:
        lsid = lsid + "?" + lsid_query

    setattr(extinfo, "lsid", rstring(lsid))
    print("lsid:", lsid)
    image.details.externalInfo = extinfo


def link_to_target(
    conn: BlitzGateway, obj: Union[omero.model.PlateI, omero.model.ImageI], kwargs: dict
) -> None:
    is_plate = isinstance(obj, omero.model.PlateI)

    target = None
    if kwargs.get("target"):
        object_id = kwargs["target"]
        if ":" in object_id:
            object_id = object_id.split(":")[1]
        if is_plate:
            target = conn.getObject("Screen", int(object_id))
        else:
            target = conn.getObject("Dataset", int(object_id))
    elif kwargs.get("target_by_name"):
        tname = kwargs["target_by_name"]
        if is_plate:
            objs = list(conn.getObjects("Screen", attributes={"name": tname}))
        else:
            objs = list(conn.getObjects("Dataset", attributes={"name": tname}))
        if len(objs) == 0:
            print("Target not found")
            return
        # If multiple targets match by name, use the last one (most recently created)
        objs.sort(key=lambda x: x.getId())
        target = objs[-1]

    if target is None:
        print("Target not found")
        return

    if is_plate:
        link = omero.model.ScreenPlateLinkI()
        link.parent = omero.model.ScreenI(target.getId(), False)
        link.child = omero.model.PlateI(obj.getId(), False)
        conn.getUpdateService().saveObject(link)
        print("Linked to Screen", target.getId())
    else:
        link = omero.model.DatasetImageLinkI()
        link.parent = omero.model.DatasetI(target.getId(), False)
        link.child = omero.model.ImageI(obj.getId(), False)
        conn.getUpdateService().saveObject(link)
        print("Linked to Dataset", target.getId())


def apply_deprecated_uri_args(uri: str, kwargs: dict) -> str:
    """
    Deprecated, will be removed: rewrite the uri with the endpoint,
    nosignrequest and parseuri arguments. endpoint is put in front of the
    bucket of a s3://<bucket>/<key> uri (or replaces the host of a http(s)
    uri), parseuri replaces http(s):// with s3:// and nosignrequest adds
    anonymous=true
    """
    endpoint = kwargs.get("endpoint")
    nosignrequest = kwargs.get("nosignrequest", False)
    parseuri = kwargs.get("parseuri", False)
    if not (endpoint or nosignrequest or parseuri):
        return uri
    warnings.warn(
        "endpoint, nosignrequest and parseuri are deprecated and will be removed. "
        "Use a s3://<endpoint>/<bucket>/<key>?anonymous=true uri instead.",
        FutureWarning,
        stacklevel=3,
    )
    parsed_uri = urlsplit(uri)
    if endpoint:
        endpoint = str(endpoint)
        if "//" not in endpoint:
            endpoint = "//" + endpoint
        netloc = urlsplit(endpoint).netloc
        if parsed_uri.scheme == "s3":
            # s3://<bucket>/<key> -> s3://<endpoint>/<bucket>/<key>
            path = "/" + parsed_uri.netloc + parsed_uri.path
            parsed_uri = parsed_uri._replace(netloc=netloc, path=path)
        else:
            parsed_uri = parsed_uri._replace(netloc=netloc)
    if parseuri and parsed_uri.scheme in ("http", "https"):
        parsed_uri = parsed_uri._replace(scheme="s3")
    if nosignrequest and "anonymous=true" not in parsed_uri.query:
        query = "&".join(filter(None, [parsed_uri.query, "anonymous=true"]))
        parsed_uri = parsed_uri._replace(query=query)
    return urlunsplit(parsed_uri)


def import_zarr(
    conn: BlitzGateway, uri: str, **kwargs: Any
) -> List[Union[omero.model.PlateI, omero.model.ImageI]]:
    # All connection params are in kwargs so they can be easily
    # passed through to e.g. set_external_info
    kwargs = kwargs.copy()  # avoid modifying caller's dict
    uri = apply_deprecated_uri_args(uri, kwargs)
    kwargs["uri"] = uri

    open_uri, storage_options, lsid_base, lsid_query = resolve_uri(
        uri,
        kwargs.get("endpoint"),
        kwargs.get("profile"),
        kwargs.get("local_profile"),
        kwargs.get("nosignrequest", False),
        kwargs.get("parseuri", False),
    )
    kwargs["lsid_base"] = lsid_base
    kwargs["lsid_query"] = lsid_query
    open_args = {"storage_options": storage_options} if storage_options else {}

    # Let zarr create the store based on the uri
    determine_zarr_format(open_uri, **open_args)
    root_group = open_group(open_uri, mode="r", **open_args, **zarr_format_args())
    store = root_group.store

    zattrs = load_attrs(store)
    objs = []
    if "plate" in zattrs:
        print("Importing: Plate")
        objs = [import_plate(conn, store, zattrs, kwargs)]
    else:
        if zattrs.get("bioformats2raw.layout") == 3:
            print("Importing: bioformats2raw.layout")
            zarr_name = get_uri_name(kwargs.get("uri", ""))
            if kwargs.get("name"):
                zarr_name = kwargs.get("name")
            # try to load OME/METADATA.ome.xml
            omexml_bytes = get_omexml_bytes(store)
            if omexml_bytes is not None:
                print("Importing OME/METADATA.ome.xml")
                rsp = full_import(conn.c, omexml_bytes, kwargs.get("wait", -1))
                for series, p in enumerate(rsp.pixels):
                    # set external info.
                    # NB: order of pixels MUST match the series 0, 1, 2...
                    image = conn.getObject("Image", p.image.id.val)
                    image_path = str(series)
                    
                    # Open the Zarr group corresponding to the current image series
                    group = zarr.open_group(store=store, mode="r", path=image_path)
                    img_ms =  OMEZarrMultiscale.from_ome_zarr(group)

                    apply_image_metadata(conn, image, img_ms, kwargs, image_path)
                    # default name is METADATA.ome.xml [series], based on clientPath?
                    new_name = image.name.replace("METADATA.ome.xml", zarr_name)
                    print("Imported Image:", image.id)
                    image.setName(new_name)
                    image.save()  # save Name and ExternalInfo
                    objs.append(image._obj)
            else:
                print("OME/METADATA.ome.xml Not Found")
                series = 0
                series_exists = True
                while series_exists:
                    try:
                        print("Checking for series:", series)
                        obj = import_image(
                            conn, store, kwargs, None, image_path=str(series)
                        )
                        objs.append(obj)
                    except (ArrayNotFoundError, GroupNotFoundError, PermissionError):
                        # PermissionError: on S3 stores without ListBucket
                        # FIXME: FileNotFoundError (zarr v3) or
                        # zarr.errors.PathNotFoundError (zarr v2)
                        series_exists = False
                    series += 1
        else:
            print("Importing: Image")
            objs = [import_image(conn, store, kwargs, zattrs)]

    if kwargs.get("target") or kwargs.get("target_by_name"):
        for obj in objs:
            link_to_target(conn, obj, kwargs=kwargs)

    return objs
