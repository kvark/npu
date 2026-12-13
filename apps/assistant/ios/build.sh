#!/bin/bash
# Builds the iOS app: the `app` binary in a bundle with Info.plist, which
# Xcode signs with automatic provisioning. Writes build/Assistant.app, then
# installs it on the connected device, unless BUILD_ONLY is set.
#
# Environment:
#   TEAM       Apple development team ID. Defaults to the team of the first
#              "Apple Development" certificate in the keychain, which Xcode
#              creates once an Apple ID is signed in (Settings > Accounts).
#   BUNDLE_ID  Bundle identifier, `dev.npu.assistant` by default.
#   DEVICE     Name, UDID or identifier of the device. Defaults to the first
#              connected iPhone or iPad.
#   MODELS     A directory to copy into the app's documents after installing,
#              such as one holding `whisper-tiny.en` and `Qwen3-0.6B`.
set -euo pipefail
cd "$(dirname "$0")"
BUNDLE_ID=${BUNDLE_ID:-dev.npu.assistant}

# Without rustup's iOS target, the standard library builds from its sources.
if [[ -d "$(rustc --print sysroot)/lib/rustlib/aarch64-apple-ios" ]]; then
    (cd .. && cargo build --release --target aarch64-apple-ios --bin app)
else
    (cd .. && RUSTC_BOOTSTRAP=1 cargo build --release --target aarch64-apple-ios --bin app \
        -Zbuild-std=std,panic_abort)
fi

TEAM=${TEAM:-$(security find-certificate -c "Apple Development" -p 2>/dev/null |
    openssl x509 -noout -subject 2>/dev/null |
    sed -n 's/.*OU *= *\([A-Z0-9]\{10\}\).*/\1/p')}
if [[ -z "$TEAM" ]]; then
    echo "error: no Apple development team: sign in to Xcode (Settings > Accounts) or set TEAM" >&2
    exit 1
fi

if [[ -z "${BUILD_ONLY:-}" ]]; then
    xcrun devicectl list devices --quiet --json-output build-devices.json >/dev/null
    UDID=$(python3 -I - build-devices.json "${DEVICE:-}" <<'EOF'
import json, sys
wanted = sys.argv[2]
for device in json.load(open(sys.argv[1]))["result"]["devices"]:
    hardware = device["hardwareProperties"]
    names = (device["identifier"], device["deviceProperties"]["name"], hardware.get("udid"))
    if wanted and wanted not in names:
        continue
    if hardware.get("platform") != "iOS" or hardware.get("reality") != "physical":
        continue
    if device["connectionProperties"].get("pairingState") != "paired":
        continue
    print(hardware["udid"])
    break
EOF
    )
    rm build-devices.json
    if [[ -z "$UDID" ]]; then
        echo "error: no paired iOS device ${DEVICE:+named '$DEVICE' }is connected" >&2
        exit 1
    fi
    DESTINATION="id=$UDID"
else
    DESTINATION="generic/platform=iOS"
fi

# A project without sources: a build phase copies the binary into the
# bundle, and Xcode provisions and signs it.
mkdir -p build/Assistant.xcodeproj
cat >build/Assistant.xcodeproj/project.pbxproj <<'EOF'
// !$*UTF8*$!
{
	archiveVersion = 1;
	classes = {
	};
	objectVersion = 56;
	objects = {
		A55E0000000000000000A001 = {isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = Assistant.app; sourceTree = BUILT_PRODUCTS_DIR; };
		A55E0000000000000000A002 = {
			isa = PBXGroup;
			children = (
				A55E0000000000000000A003,
			);
			sourceTree = "<group>";
		};
		A55E0000000000000000A003 = {
			isa = PBXGroup;
			children = (
				A55E0000000000000000A001,
			);
			name = Products;
			sourceTree = "<group>";
		};
		A55E0000000000000000A004 = {
			isa = PBXNativeTarget;
			buildConfigurationList = A55E0000000000000000A005;
			buildPhases = (
				A55E0000000000000000A006,
			);
			buildRules = (
			);
			dependencies = (
			);
			name = Assistant;
			productName = Assistant;
			productReference = A55E0000000000000000A001;
			productType = "com.apple.product-type.application";
		};
		A55E0000000000000000A006 = {
			isa = PBXShellScriptBuildPhase;
			alwaysOutOfDate = 1;
			buildActionMask = 2147483647;
			files = (
			);
			inputPaths = (
			);
			name = "Copy the binary";
			outputPaths = (
				"$(TARGET_BUILD_DIR)/$(EXECUTABLE_PATH)",
			);
			runOnlyForDeploymentPostprocessing = 0;
			shellPath = /bin/sh;
			shellScript = "set -e\nmkdir -p \"$TARGET_BUILD_DIR/$WRAPPER_NAME\"\ncp \"$APP_BINARY\" \"$TARGET_BUILD_DIR/$EXECUTABLE_PATH\"\n";
		};
		A55E0000000000000000A007 = {
			isa = PBXProject;
			attributes = {
				BuildIndependentTargetsInParallel = 1;
				LastUpgradeCheck = 1600;
			};
			buildConfigurationList = A55E0000000000000000A008;
			compatibilityVersion = "Xcode 14.0";
			developmentRegion = en;
			hasScannedForEncodings = 0;
			knownRegions = (
				en,
				Base,
			);
			mainGroup = A55E0000000000000000A002;
			productRefGroup = A55E0000000000000000A003;
			projectDirPath = "";
			projectRoot = "";
			targets = (
				A55E0000000000000000A004,
			);
		};
		A55E0000000000000000A009 = {
			isa = XCBuildConfiguration;
			buildSettings = {
				ALWAYS_SEARCH_USER_PATHS = NO;
				ENABLE_USER_SCRIPT_SANDBOXING = NO;
				IPHONEOS_DEPLOYMENT_TARGET = 15.0;
				SDKROOT = iphoneos;
			};
			name = Release;
		};
		A55E0000000000000000A00A = {
			isa = XCBuildConfiguration;
			buildSettings = {
				CODE_SIGN_STYLE = Automatic;
				PRODUCT_NAME = Assistant;
				TARGETED_DEVICE_FAMILY = "1,2";
			};
			name = Release;
		};
		A55E0000000000000000A008 = {
			isa = XCConfigurationList;
			buildConfigurations = (
				A55E0000000000000000A009,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Release;
		};
		A55E0000000000000000A005 = {
			isa = XCConfigurationList;
			buildConfigurations = (
				A55E0000000000000000A00A,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Release;
		};
	};
	rootObject = A55E0000000000000000A007;
}
EOF

SIGNING=(-allowProvisioningUpdates -allowProvisioningDeviceRegistration)
if [[ -n "${BUILD_ONLY:-}" ]]; then
    SIGNING=(CODE_SIGNING_ALLOWED=NO)
fi
if ! xcodebuild -project build/Assistant.xcodeproj -scheme Assistant -configuration Release \
    -destination "$DESTINATION" -derivedDataPath build/derived "${SIGNING[@]}" \
    DEVELOPMENT_TEAM="$TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" \
    INFOPLIST_FILE="$(pwd)/Info.plist" APP_BINARY="$(pwd)/../target/aarch64-apple-ios/release/app" \
    build >build/xcodebuild.log 2>&1; then
    grep -E "error:" build/xcodebuild.log >&2 || tail -n 20 build/xcodebuild.log >&2
    echo "error: xcodebuild failed, see $(pwd)/build/xcodebuild.log" >&2
    exit 1
fi
rm -rf build/Assistant.app
cp -R build/derived/Build/Products/Release-iphoneos/Assistant.app build/
echo "Built $(pwd)/build/Assistant.app"
if [[ -n "${BUILD_ONLY:-}" ]]; then
    exit 0
fi

xcrun devicectl device install app --device "$UDID" --quiet build/Assistant.app >/dev/null
echo "Installed $BUNDLE_ID"
if [[ -n "${MODELS:-}" ]]; then
    xcrun devicectl device copy to --device "$UDID" --quiet \
        --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
        --source "$MODELS" --destination Documents >/dev/null
    echo "Copied $MODELS into its documents"
fi
