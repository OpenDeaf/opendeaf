#!/usr/bin/env python3
"""Generate the 1024x1024 OpenDeaf AppIcon PNG and deterministic OpenDeaf.xcodeproj."""

from __future__ import annotations

import hashlib
import math
import struct
import zlib
from pathlib import Path

IOS_ROOT = Path(__file__).resolve().parent
APP_DIR = IOS_ROOT / "OpenDeaf"
TEST_DIR = IOS_ROOT / "OpenDeafTests"
XCODEPROJ = IOS_ROOT / "OpenDeaf.xcodeproj"


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def render_app_icon(out_path: Path, size: int = 1024) -> None:
    """Render a minimal high-craft obsidian + cyan-teal hand-wave emblem PNG (RGB)."""
    if out_path.is_file():
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 512 raster upscaled? Better: 1024x1024 exact vectorized distance field in fast integer/float loops (~0.8s with row reuse? Let's render 512 then nearest? No, 1024 direct numpy if installed or 512->1024!)
    try:
        import numpy as np  # type: ignore

        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        u = (xx + 0.5) / size * 2.0 - 1.0
        v = (yy + 0.5) / size * 2.0 - 1.0
        r2 = u * u + v * v

        # Deep obsidian slate backdrop + subtle radial teal top glow
        glow = np.exp(-((u + 0.15) ** 2 + (v + 0.25) ** 2) * 1.45)
        bg_r = 6.0 + 18.0 * glow
        bg_g = 10.0 + 52.0 * glow
        bg_b = 18.0 + 62.0 * glow

        # Soft glowing studio halo ring
        ring_d = np.abs(np.sqrt(r2) - 0.56)
        ring_a = np.clip(1.0 - ring_d / 0.015, 0.0, 1.0) * 0.20 + np.exp(-ring_d * ring_d * 220.0) * 0.16

        # Four clean balanced capsule strokes forming an abstract signing hand silhouette
        shapes = np.zeros_like(u)
        bars = [
            (-0.31, 0.11, -0.10, 0.20, 0.056),
            (-0.10, -0.02, -0.03, 0.29, 0.058),
            (0.11, -0.04, 0.04, 0.30, 0.058),
            (0.32, 0.08, 0.12, 0.20, 0.054),
        ]
        for cx, cy, tilt, half_h, radius in bars:
            du = u - cx
            dv = v - cy
            st, ct = math.sin(tilt), math.cos(tilt)
            along = du * st + dv * ct
            perp = du * ct - dv * st
            clamped = np.clip(along, -half_h, half_h)
            dist = np.sqrt((along - clamped) ** 2 + perp * perp) - radius
            shapes = np.maximum(shapes, np.clip(0.5 - dist * size * 0.45, 0.0, 1.0))

        fg = np.clip(shapes, 0.0, 1.0)
        grad = np.clip((0.5 - v * 0.45 + u * 0.25), 0.0, 1.0)

        # Cyan-teal (#2DD4BF) -> Emerald (#34D399) gradient across emblem
        fg_r = 45.0 * (1.0 - grad) + 94.0 * grad
        fg_g = 212.0 * (1.0 - grad) + 234.0 * grad
        fg_b = 191.0 * (1.0 - grad) + 212.0 * grad

        out_r = bg_r * (1.0 - ring_a) + 45.0 * ring_a
        out_g = bg_g * (1.0 - ring_a) + 212.0 * ring_a
        out_b = bg_b * (1.0 - ring_a) + 191.0 * ring_a

        out_r = np.clip(out_r * (1.0 - fg) + fg_r * fg, 0, 255).astype(np.uint8)
        out_g = np.clip(out_g * (1.0 - fg) + fg_g * fg, 0, 255).astype(np.uint8)
        out_b = np.clip(out_b * (1.0 - fg) + fg_b * fg, 0, 255).astype(np.uint8)
        rgb = np.stack([out_r, out_g, out_b], axis=-1)
        raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(size))
    except ImportError:
        raw = b"".join(b"\x00" + (b"\x0a\x26\x30" * size) for _ in range(size))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    out_path.write_bytes(png)


def _uid(seed: str) -> str:
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:24].upper()


def generate_xcodeproj() -> None:
    render_app_icon(APP_DIR / "Assets.xcassets" / "AppIcon.appiconset" / "AppIcon-1024.png", size=1024)

    swift_app = sorted(p.relative_to(IOS_ROOT) for p in APP_DIR.rglob("*.swift"))
    swift_tests = sorted(p.relative_to(IOS_ROOT) for p in TEST_DIR.rglob("*.swift")) if TEST_DIR.is_dir() else []
    resources = sorted(
        p.relative_to(IOS_ROOT)
        for p in (APP_DIR / "Resources").iterdir()
        if p.is_file() and p.suffix.lower() in {".json", ".vrm", ".od3m", ".xcstrings"}
    )
    assets_rel = Path("OpenDeaf/Assets.xcassets")

    file_refs: list[str] = []
    build_files: list[str] = []
    app_sources_ids: list[str] = []
    test_sources_ids: list[str] = []
    app_resources_ids: list[str] = []
    app_frameworks_ids: list[tuple[str, str]] = []

    def add_file_ref(rel: Path, ftype: str) -> str:
        fid = _uid(f"ref:{rel.as_posix()}")
        name = rel.name
        file_refs.append(
            f'\t\t{fid} /* {name} */ = {{isa = PBXFileReference; lastKnownFileType = {ftype}; path = "{rel.as_posix()}"; sourceTree = "<group>"; }};'
        )
        return fid

    def add_build_file(rel: Path, fid: str, tag: str) -> str:
        bid = _uid(f"bf:{tag}:{rel.as_posix()}")
        build_files.append(
            f'\t\t{bid} /* {rel.name} in {tag} */ = {{isa = PBXBuildFile; fileRef = {fid} /* {rel.name} */; }};'
        )
        return bid

    group_children: dict[str, list[tuple[str, str]]] = {}

    def register_in_group(rel: Path, fid: str) -> None:
        parent = rel.parent.as_posix()
        group_children.setdefault(parent, []).append((rel.name, fid))

    for rel in swift_app:
        fid = add_file_ref(rel, "sourcecode.swift")
        bid = add_build_file(rel, fid, "Sources")
        app_sources_ids.append((bid, rel.name))
        register_in_group(rel, fid)

    for rel in swift_tests:
        fid = add_file_ref(rel, "sourcecode.swift")
        bid = add_build_file(rel, fid, "Sources")
        test_sources_ids.append((bid, rel.name))
        register_in_group(rel, fid)

    for rel in resources:
        ftype = {".json": "text.json", ".xcstrings": "text.json.xcstrings"}.get(rel.suffix.lower(), "file")
        fid = add_file_ref(rel, ftype)
        bid = add_build_file(rel, fid, "Resources")
        app_resources_ids.append((bid, rel.name))
        register_in_group(rel, fid)

    vrmkit_pkg_id = _uid("pkg:https://github.com/tattn/VRMKit.git")
    libwebp_pkg_id = _uid("pkg:https://github.com/SDWebImage/libwebp-Xcode.git")
    pkg_products = [
        (vrmkit_pkg_id, "VRMKit", "VRMKit"),
        (vrmkit_pkg_id, "VRMKit", "VRMRealityKit"),
        (libwebp_pkg_id, "libwebp-Xcode", "libwebp"),
    ]
    pkg_dep_ids: list[tuple[str, str, str, str]] = []
    for pkg_id, pkg_name, prod in pkg_products:
        dep_id = _uid(f"pkgdep:{prod}")
        bf_id = _uid(f"bf:Frameworks:{prod}")
        pkg_dep_ids.append((dep_id, prod, pkg_id, pkg_name))
        app_frameworks_ids.append((bf_id, prod))
        build_files.append(
            f'\t\t{bf_id} /* {prod} in Frameworks */ = {{isa = PBXBuildFile; productRef = {dep_id} /* {prod} */; }};'
        )

    assets_fid = add_file_ref(assets_rel, "folder.assetcatalog")
    assets_bid = add_build_file(assets_rel, assets_fid, "Resources")
    app_resources_ids.append((assets_bid, assets_rel.name))
    register_in_group(assets_rel, assets_fid)

    info_plist_rel = Path("OpenDeaf/Info.plist")
    info_fid = add_file_ref(info_plist_rel, "text.plist.xml")
    register_in_group(info_plist_rel, info_fid)

    app_product_id = _uid("product:OpenDeaf.app")
    test_product_id = _uid("product:OpenDeafTests.xctest")

    # Build hierarchy of PBXGroup entries
    all_dirs = sorted(set(group_children.keys()) | {".", "OpenDeaf", "OpenDeafTests"})
    # Ensure intermediate dirs exist in tree
    expanded_dirs = set(all_dirs)
    for d in list(all_dirs):
        p = Path(d)
        while p != Path(".") and str(p) != "":
            expanded_dirs.add(p.as_posix())
            p = p.parent

    subgroups: dict[str, list[tuple[str, str]]] = {}
    for d in sorted(expanded_dirs):
        if d == ".":
            continue
        parent = Path(d).parent.as_posix()
        subgroups.setdefault(parent, []).append((Path(d).name, _uid(f"grp:{d}")))

    pbx_groups: list[str] = []
    for d in sorted(expanded_dirs):
        gid = _uid(f"grp:{d}")
        entries = []
        for sub_name, sub_gid in sorted(subgroups.get(d, [])):
            entries.append(f"\t\t\t\t{sub_gid} /* {sub_name} */,")
        for f_name, fid in sorted(group_children.get(d, [])):
            entries.append(f"\t\t\t\t{fid} /* {f_name} */,")
        if d == ".":
            entries.append(f"\t\t\t\t{_uid('grp:Products')} /* Products */,")
        children_str = "\n".join(entries)
        label = d if d != "." else "ROOT"
        pbx_groups.append(
            f"""\t\t{gid} /* {label} */ = {{
\t\t\tisa = PBXGroup;
\t\t\tchildren = (
{children_str}
\t\t\t);
\t\t\tsourceTree = "<group>";
\t\t}};"""
        )

    pbx_groups.append(
        f"""\t\t{_uid('grp:Products')} /* Products */ = {{
\t\t\tisa = PBXGroup;
\t\t\tchildren = (
\t\t\t\t{app_product_id} /* OpenDeaf.app */,
\t\t\t\t{test_product_id} /* OpenDeafTests.xctest */,
\t\t\t);
\t\t\tname = Products;
\t\t\tsourceTree = "<group>";
\t\t}};"""
    )

    project_id = _uid("project:OpenDeaf")
    main_group_id = _uid("grp:.")
    products_group_id = _uid("grp:Products")
    app_target_id = _uid("target:OpenDeaf")
    test_target_id = _uid("target:OpenDeafTests")
    app_sources_phase = _uid("phase:app:sources")
    app_resources_phase = _uid("phase:app:resources")
    app_frameworks_phase = _uid("phase:app:frameworks")
    test_sources_phase = _uid("phase:test:sources")
    test_frameworks_phase = _uid("phase:test:frameworks")
    test_resources_phase = _uid("phase:test:resources")
    test_dep_id = _uid("dep:test->app")
    test_proxy_id = _uid("proxy:test->app")

    proj_cfg_list = _uid("cfglist:project")
    proj_dbg = _uid("cfg:project:Debug")
    proj_rel = _uid("cfg:project:Release")
    app_cfg_list = _uid("cfglist:app")
    app_dbg = _uid("cfg:app:Debug")
    app_rel = _uid("cfg:app:Release")
    test_cfg_list = _uid("cfglist:test")
    test_dbg = _uid("cfg:test:Debug")
    test_rel = _uid("cfg:test:Release")

    def fmt_phase_files(items: list[tuple[str, str]]) -> str:
        return "\n".join(f"\t\t\t\t{bid} /* {name} */," for bid, name in items)

    pkg_deps_list = "\n".join(
        f"\t\t\t\t{did} /* {pname} */," for did, pname, _, _ in pkg_dep_ids
    )
    pkg_deps_section = "\n".join(
        f"\t\t{did} /* {pname} */ = {{\n"
        f"\t\t\tisa = XCSwiftPackageProductDependency;\n"
        f'\t\t\tpackage = {pkg_id} /* XCRemoteSwiftPackageReference "{pkg_name}" */;\n'
        f"\t\t\tproductName = {pname};\n"
        f"\t\t}};"
        for did, pname, pkg_id, pkg_name in pkg_dep_ids
    )

    pbxproj = f"""// !$*UTF8*$!
{{
\tarchiveVersion = 1;
\tclasses = {{
\t}};
\tobjectVersion = 56;
\tobjects = {{

/* Begin PBXBuildFile section */
{chr(10).join(build_files)}
/* End PBXBuildFile section */

/* Begin PBXContainerItemProxy section */
\t\t{test_proxy_id} /* PBXContainerItemProxy */ = {{
\t\t\tisa = PBXContainerItemProxy;
\t\t\tcontainerPortal = {project_id} /* Project object */;
\t\t\tproxyType = 1;
\t\t\tremoteGlobalIDString = {app_target_id};
\t\t\tremoteInfo = OpenDeaf;
\t\t}};
/* End PBXContainerItemProxy section */

/* Begin PBXFileReference section */
\t\t{app_product_id} /* OpenDeaf.app */ = {{isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = OpenDeaf.app; sourceTree = BUILT_PRODUCTS_DIR; }};
\t\t{test_product_id} /* OpenDeafTests.xctest */ = {{isa = PBXFileReference; explicitFileType = wrapper.cfbundle; includeInIndex = 0; path = OpenDeafTests.xctest; sourceTree = BUILT_PRODUCTS_DIR; }};
{chr(10).join(file_refs)}
/* End PBXFileReference section */

/* Begin PBXFrameworksBuildPhase section */
\t\t{app_frameworks_phase} /* Frameworks */ = {{
\t\t\tisa = PBXFrameworksBuildPhase;
\t\t\tbuildActionMask = 2147483647;
\t\t\tfiles = (
{fmt_phase_files(app_frameworks_ids)}
\t\t\t);
\t\t\trunOnlyForDeploymentPostprocessing = 0;
\t\t}};
\t\t{test_frameworks_phase} /* Frameworks */ = {{
\t\t\tisa = PBXFrameworksBuildPhase;
\t\t\tbuildActionMask = 2147483647;
\t\t\tfiles = (
\t\t\t);
\t\t\trunOnlyForDeploymentPostprocessing = 0;
\t\t}};
/* End PBXFrameworksBuildPhase section */

/* Begin PBXGroup section */
{chr(10).join(pbx_groups)}
/* End PBXGroup section */

/* Begin PBXNativeTarget section */
\t\t{app_target_id} /* OpenDeaf */ = {{
\t\t\tisa = PBXNativeTarget;
\t\t\tbuildConfigurationList = {app_cfg_list} /* Build configuration list for PBXNativeTarget "OpenDeaf" */;
\t\t\tbuildPhases = (
\t\t\t\t{app_sources_phase} /* Sources */,
\t\t\t\t{app_frameworks_phase} /* Frameworks */,
\t\t\t\t{app_resources_phase} /* Resources */,
\t\t\t);
\t\t\tbuildRules = (
\t\t\t);
\t\t\tdependencies = (
\t\t\t);
\t\t\tname = OpenDeaf;
\t\t\tpackageProductDependencies = (
{pkg_deps_list}
\t\t\t);
\t\t\tproductName = OpenDeaf;
\t\t\tproductReference = {app_product_id} /* OpenDeaf.app */;
\t\t\tproductType = "com.apple.product-type.application";
\t\t}};
\t\t{test_target_id} /* OpenDeafTests */ = {{
\t\t\tisa = PBXNativeTarget;
\t\t\tbuildConfigurationList = {test_cfg_list} /* Build configuration list for PBXNativeTarget "OpenDeafTests" */;
\t\t\tbuildPhases = (
\t\t\t\t{test_sources_phase} /* Sources */,
\t\t\t\t{test_frameworks_phase} /* Frameworks */,
\t\t\t\t{test_resources_phase} /* Resources */,
\t\t\t);
\t\t\tbuildRules = (
\t\t\t);
\t\t\tdependencies = (
\t\t\t\t{test_dep_id} /* PBXTargetDependency */,
\t\t\t);
\t\t\tname = OpenDeafTests;
\t\t\tproductName = OpenDeafTests;
\t\t\tproductReference = {test_product_id} /* OpenDeafTests.xctest */;
\t\t\tproductType = "com.apple.product-type.bundle.unit-test";
\t\t}};
/* End PBXNativeTarget section */

/* Begin PBXProject section */
\t\t{project_id} /* Project object */ = {{
\t\t\tisa = PBXProject;
\t\t\tattributes = {{
\t\t\t\tBuildIndependentTargetsInParallel = 1;
\t\t\t\tLastSwiftUpdateCheck = 2640;
\t\t\t\tLastUpgradeCheck = 2640;
\t\t\t\tTargetAttributes = {{
\t\t\t\t\t{app_target_id} = {{
\t\t\t\t\t\tCreatedOnToolsVersion = 26.4;
\t\t\t\t\t}};
\t\t\t\t\t{test_target_id} = {{
\t\t\t\t\t\tCreatedOnToolsVersion = 26.4;
\t\t\t\t\t\tTestTargetID = {app_target_id};
\t\t\t\t\t}};
\t\t\t\t}};
\t\t\t}};
\t\t\tbuildConfigurationList = {proj_cfg_list} /* Build configuration list for PBXProject "OpenDeaf" */;
\t\t\tcompatibilityVersion = "Xcode 14.0";
\t\t\tdevelopmentRegion = en;
\t\t\thasScannedForEncodings = 0;
\t\t\tknownRegions = (
\t\t\t\ten,
\t\t\t\t"zh-Hant",
\t\t\t\t"zh-Hans",
\t\t\t\tBase,
\t\t\t);
\t\t\tmainGroup = {main_group_id};
\t\t\tpackageReferences = (
\t\t\t\t{vrmkit_pkg_id} /* XCRemoteSwiftPackageReference "VRMKit" */,
\t\t\t\t{libwebp_pkg_id} /* XCRemoteSwiftPackageReference "libwebp-Xcode" */,
\t\t\t);
\t\t\tproductRefGroup = {products_group_id} /* Products */;
\t\t\tprojectDirPath = "";
\t\t\tprojectRoot = "";
\t\t\ttargets = (
\t\t\t\t{app_target_id} /* OpenDeaf */,
\t\t\t\t{test_target_id} /* OpenDeafTests */,
\t\t\t);
\t\t}};
/* End PBXProject section */

/* Begin PBXResourcesBuildPhase section */
\t\t{app_resources_phase} /* Resources */ = {{
\t\t\tisa = PBXResourcesBuildPhase;
\t\t\tbuildActionMask = 2147483647;
\t\t\tfiles = (
{fmt_phase_files(app_resources_ids)}
\t\t\t);
\t\t\trunOnlyForDeploymentPostprocessing = 0;
\t\t}};
\t\t{test_resources_phase} /* Resources */ = {{
\t\t\tisa = PBXResourcesBuildPhase;
\t\t\tbuildActionMask = 2147483647;
\t\t\tfiles = (
\t\t\t);
\t\t\trunOnlyForDeploymentPostprocessing = 0;
\t\t}};
/* End PBXResourcesBuildPhase section */

/* Begin PBXSourcesBuildPhase section */
\t\t{app_sources_phase} /* Sources */ = {{
\t\t\tisa = PBXSourcesBuildPhase;
\t\t\tbuildActionMask = 2147483647;
\t\t\tfiles = (
{fmt_phase_files(app_sources_ids)}
\t\t\t);
\t\t\trunOnlyForDeploymentPostprocessing = 0;
\t\t}};
\t\t{test_sources_phase} /* Sources */ = {{
\t\t\tisa = PBXSourcesBuildPhase;
\t\t\tbuildActionMask = 2147483647;
\t\t\tfiles = (
{fmt_phase_files(test_sources_ids)}
\t\t\t);
\t\t\trunOnlyForDeploymentPostprocessing = 0;
\t\t}};
/* End PBXSourcesBuildPhase section */

/* Begin PBXTargetDependency section */
\t\t{test_dep_id} /* PBXTargetDependency */ = {{
\t\t\tisa = PBXTargetDependency;
\t\t\ttarget = {app_target_id} /* OpenDeaf */;
\t\t\ttargetProxy = {test_proxy_id} /* PBXContainerItemProxy */;
\t\t}};
/* End PBXTargetDependency section */

/* Begin XCBuildConfiguration section */
\t\t{proj_dbg} /* Debug */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tALWAYS_SEARCH_USER_PATHS = NO;
\t\t\t\tCLANG_ENABLE_MODULES = YES;
\t\t\t\tCLANG_ENABLE_OBJC_ARC = YES;
\t\t\t\tCOPY_PHASE_STRIP = NO;
\t\t\t\tDEBUG_INFORMATION_FORMAT = dwarf;
\t\t\t\tENABLE_TESTABILITY = YES;
\t\t\t\tIPHONEOS_DEPLOYMENT_TARGET = 18.0;
\t\t\t\tONLY_ACTIVE_ARCH = YES;
\t\t\t\tSDKROOT = iphoneos;
\t\t\t\tSWIFT_ACTIVE_COMPILATION_CONDITIONS = "DEBUG $(inherited)";
\t\t\t\tSWIFT_OPTIMIZATION_LEVEL = "-Onone";
\t\t\t\tSWIFT_VERSION = 5.0;
\t\t\t}};
\t\t\tname = Debug;
\t\t}};
\t\t{proj_rel} /* Release */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tALWAYS_SEARCH_USER_PATHS = NO;
\t\t\t\tCLANG_ENABLE_MODULES = YES;
\t\t\t\tCLANG_ENABLE_OBJC_ARC = YES;
\t\t\t\tCOPY_PHASE_STRIP = NO;
\t\t\t\tDEBUG_INFORMATION_FORMAT = "dwarf-with-dsym";
\t\t\t\tENABLE_NS_ASSERTIONS = NO;
\t\t\t\tIPHONEOS_DEPLOYMENT_TARGET = 18.0;
\t\t\t\tSDKROOT = iphoneos;
\t\t\t\tSWIFT_COMPILATION_MODE = wholemodule;
\t\t\t\tSWIFT_VERSION = 5.0;
\t\t\t}};
\t\t\tname = Release;
\t\t}};
\t\t{app_dbg} /* Debug */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tASSETCATALOG_COMPILER_APPICON_NAME = AppIcon;
\t\t\t\tASSETCATALOG_COMPILER_GLOBAL_ACCENT_COLOR_NAME = AccentColor;
\t\t\t\tCODE_SIGN_STYLE = Automatic;
\t\t\t\tCURRENT_PROJECT_VERSION = 1;
\t\t\t\tDEVELOPMENT_TEAM = "";
\t\t\t\tENABLE_PREVIEWS = YES;
\t\t\t\tGENERATE_INFOPLIST_FILE = NO;
\t\t\t\tINFOPLIST_FILE = OpenDeaf/Info.plist;
\t\t\t\tLD_RUNPATH_SEARCH_PATHS = (
\t\t\t\t\t"$(inherited)",
\t\t\t\t\t"@executable_path/Frameworks",
\t\t\t\t);
\t\t\t\tMARKETING_VERSION = 0.2.0;
\t\t\t\tPRODUCT_BUNDLE_IDENTIFIER = com.opendeaf.familybeta;
\t\t\t\tPRODUCT_NAME = "$(TARGET_NAME)";
\t\t\t\tSWIFT_EMIT_LOC_STRINGS = YES;
\t\t\t\tTARGETED_DEVICE_FAMILY = "1,2";
\t\t\t}};
\t\t\tname = Debug;
\t\t}};
\t\t{app_rel} /* Release */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tASSETCATALOG_COMPILER_APPICON_NAME = AppIcon;
\t\t\t\tASSETCATALOG_COMPILER_GLOBAL_ACCENT_COLOR_NAME = AccentColor;
\t\t\t\tCODE_SIGN_STYLE = Automatic;
\t\t\t\tCURRENT_PROJECT_VERSION = 1;
\t\t\t\tDEVELOPMENT_TEAM = "";
\t\t\t\tENABLE_PREVIEWS = YES;
\t\t\t\tGENERATE_INFOPLIST_FILE = NO;
\t\t\t\tINFOPLIST_FILE = OpenDeaf/Info.plist;
\t\t\t\tLD_RUNPATH_SEARCH_PATHS = (
\t\t\t\t\t"$(inherited)",
\t\t\t\t\t"@executable_path/Frameworks",
\t\t\t\t);
\t\t\t\tMARKETING_VERSION = 0.2.0;
\t\t\t\tPRODUCT_BUNDLE_IDENTIFIER = com.opendeaf.familybeta;
\t\t\t\tPRODUCT_NAME = "$(TARGET_NAME)";
\t\t\t\tSWIFT_EMIT_LOC_STRINGS = YES;
\t\t\t\tTARGETED_DEVICE_FAMILY = "1,2";
\t\t\t}};
\t\t\tname = Release;
\t\t}};
\t\t{test_dbg} /* Debug */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tBUNDLE_LOADER = "$(TEST_HOST)";
\t\t\t\tCODE_SIGN_STYLE = Automatic;
\t\t\t\tCURRENT_PROJECT_VERSION = 1;
\t\t\t\tDEVELOPMENT_TEAM = "";
\t\t\t\tGENERATE_INFOPLIST_FILE = YES;
\t\t\t\tMARKETING_VERSION = 0.2.0;
\t\t\t\tPRODUCT_BUNDLE_IDENTIFIER = com.opendeaf.familybeta.tests;
\t\t\t\tPRODUCT_NAME = "$(TARGET_NAME)";
\t\t\t\tTARGETED_DEVICE_FAMILY = "1,2";
\t\t\t\tTEST_HOST = "$(BUILT_PRODUCTS_DIR)/OpenDeaf.app/$(BUNDLE_EXECUTABLE_FOLDER_PATH)/OpenDeaf";
\t\t\t}};
\t\t\tname = Debug;
\t\t}};
\t\t{test_rel} /* Release */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tBUNDLE_LOADER = "$(TEST_HOST)";
\t\t\t\tCODE_SIGN_STYLE = Automatic;
\t\t\t\tCURRENT_PROJECT_VERSION = 1;
\t\t\t\tDEVELOPMENT_TEAM = "";
\t\t\t\tGENERATE_INFOPLIST_FILE = YES;
\t\t\t\tMARKETING_VERSION = 0.2.0;
\t\t\t\tPRODUCT_BUNDLE_IDENTIFIER = com.opendeaf.familybeta.tests;
\t\t\t\tPRODUCT_NAME = "$(TARGET_NAME)";
\t\t\t\tTARGETED_DEVICE_FAMILY = "1,2";
\t\t\t\tTEST_HOST = "$(BUILT_PRODUCTS_DIR)/OpenDeaf.app/$(BUNDLE_EXECUTABLE_FOLDER_PATH)/OpenDeaf";
\t\t\t}};
\t\t\tname = Release;
\t\t}};
/* End XCBuildConfiguration section */

/* Begin XCConfigurationList section */
\t\t{proj_cfg_list} /* Build configuration list for PBXProject "OpenDeaf" */ = {{
\t\t\tisa = XCConfigurationList;
\t\t\tbuildConfigurations = (
\t\t\t\t{proj_dbg} /* Debug */,
\t\t\t\t{proj_rel} /* Release */,
\t\t\t);
\t\t\tdefaultConfigurationIsVisible = 0;
\t\t\tdefaultConfigurationName = Debug;
\t\t}};
\t\t{app_cfg_list} /* Build configuration list for PBXNativeTarget "OpenDeaf" */ = {{
\t\t\tisa = XCConfigurationList;
\t\t\tbuildConfigurations = (
\t\t\t\t{app_dbg} /* Debug */,
\t\t\t\t{app_rel} /* Release */,
\t\t\t);
\t\t\tdefaultConfigurationIsVisible = 0;
\t\t\tdefaultConfigurationName = Debug;
\t\t}};
\t\t{test_cfg_list} /* Build configuration list for PBXNativeTarget "OpenDeafTests" */ = {{
\t\t\tisa = XCConfigurationList;
\t\t\tbuildConfigurations = (
\t\t\t\t{test_dbg} /* Debug */,
\t\t\t\t{test_rel} /* Release */,
\t\t\t);
\t\t\tdefaultConfigurationIsVisible = 0;
\t\t\tdefaultConfigurationName = Debug;
\t\t}};
/* End XCConfigurationList section */
/* Begin XCRemoteSwiftPackageReference section */
\t\t{vrmkit_pkg_id} /* XCRemoteSwiftPackageReference "VRMKit" */ = {{
\t\t\tisa = XCRemoteSwiftPackageReference;
\t\t\trepositoryURL = "https://github.com/tattn/VRMKit.git";
\t\t\trequirement = {{
\t\t\t\tkind = upToNextMajorVersion;
\t\t\t\tminimumVersion = 0.11.0;
\t\t\t}};
\t\t}};
\t\t{libwebp_pkg_id} /* XCRemoteSwiftPackageReference "libwebp-Xcode" */ = {{
\t\t\tisa = XCRemoteSwiftPackageReference;
\t\t\trepositoryURL = "https://github.com/SDWebImage/libwebp-Xcode.git";
\t\t\trequirement = {{
\t\t\t\tkind = upToNextMajorVersion;
\t\t\t\tminimumVersion = 1.3.0;
\t\t\t}};
\t\t}};
/* End XCRemoteSwiftPackageReference section */
/* Begin XCSwiftPackageProductDependency section */
{pkg_deps_section}
/* End XCSwiftPackageProductDependency section */
\t}};
\trootObject = {project_id} /* Project object */;
}}
"""
    XCODEPROJ.mkdir(parents=True, exist_ok=True)
    (XCODEPROJ / "project.pbxproj").write_text(pbxproj, encoding="utf-8")

    schemes_dir = XCODEPROJ / "xcshareddata" / "xcschemes"
    schemes_dir.mkdir(parents=True, exist_ok=True)
    xcscheme = f"""<?xml version="1.0" encoding="UTF-8"?>
<Scheme LastUpgradeVersion = "2640" version = "1.7">
   <BuildAction parallelizeBuildables = "YES" buildImplicitDependencies = "YES">
      <BuildActionEntries>
         <BuildActionEntry buildForTesting = "YES" buildForRunning = "YES" buildForProfiling = "YES" buildForArchiving = "YES" buildForAnalyzing = "YES">
            <BuildableReference BuildableIdentifier = "primary" BlueprintIdentifier = "{app_target_id}" BuildableName = "OpenDeaf.app" BlueprintName = "OpenDeaf" ReferencedContainer = "container:OpenDeaf.xcodeproj">
            </BuildableReference>
         </BuildActionEntry>
      </BuildActionEntries>
   </BuildAction>
   <TestAction buildConfiguration = "Debug" selectedDebuggerIdentifier = "Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier = "Xcode.DebuggerFoundation.Launcher.LLDB" shouldUseLaunchSchemeArgsEnv = "YES">
      <Testables>
         <TestableReference skipped = "NO">
            <BuildableReference BuildableIdentifier = "primary" BlueprintIdentifier = "{test_target_id}" BuildableName = "OpenDeafTests.xctest" BlueprintName = "OpenDeafTests" ReferencedContainer = "container:OpenDeaf.xcodeproj">
            </BuildableReference>
         </TestableReference>
      </Testables>
   </TestAction>
   <LaunchAction buildConfiguration = "Debug" selectedDebuggerIdentifier = "Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier = "Xcode.DebuggerFoundation.Launcher.LLDB" launchStyle = "0" useCustomWorkingDirectory = "NO" ignoresPersistentStateOnLaunch = "NO" debugDocumentVersioning = "YES" allowLocationSimulation = "YES">
      <BuildableProductRunnable runnableDebuggingMode = "0">
         <BuildableReference BuildableIdentifier = "primary" BlueprintIdentifier = "{app_target_id}" BuildableName = "OpenDeaf.app" BlueprintName = "OpenDeaf" ReferencedContainer = "container:OpenDeaf.xcodeproj">
         </BuildableReference>
      </BuildableProductRunnable>
   </LaunchAction>
</Scheme>
"""
    (schemes_dir / "OpenDeaf.xcscheme").write_text(xcscheme, encoding="utf-8")


if __name__ == "__main__":
    generate_xcodeproj()
    print(f"Generated {XCODEPROJ}")
