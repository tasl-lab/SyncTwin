#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd -- "${script_dir}/.." && pwd)"
third_party_dir="${repository_root}/third_party"
weights_dir="${repository_root}/weights"

sam2_commit="2b90b9f5ceec907a1c18123530e92e794ad901a4"
vggt_commit="a288dd0f14786c93483e45524328726ab7b1b4ce"
foundationpose_commit="a1b694b83e633c2cb6115b9063d940a687759392"

usage() {
    echo "Usage: $0 {sam2|sam2-large|vggt|yolo|foundationpose|all} [...]"
    echo "External source is cloned under third_party/ and weights under weights/."
}

clone_pinned() {
    local url="$1"
    local destination="$2"
    local commit="$3"
    if [[ -d "${destination}/.git" ]]; then
        local current_commit
        current_commit="$(git -C "${destination}" rev-parse HEAD)"
        if [[ "${current_commit}" != "${commit}" ]]; then
            echo "Existing checkout is not at the tested revision:" >&2
            echo "  ${destination}" >&2
            echo "  current: ${current_commit}" >&2
            echo "  expected: ${commit}" >&2
            echo "Move/remove it or check out the expected revision explicitly." >&2
            exit 2
        fi
        echo "Using pinned checkout: ${destination}"
        return
    fi
    if [[ -e "${destination}" ]]; then
        echo "Destination exists but is not a Git checkout: ${destination}" >&2
        exit 2
    fi
    git clone --filter=blob:none "${url}" "${destination}"
    git -C "${destination}" checkout --detach "${commit}"
}

download() {
    local url="$1"
    local destination="$2"
    if [[ -s "${destination}" ]]; then
        echo "Using existing weight: ${destination}"
        return
    fi
    mkdir -p "$(dirname -- "${destination}")"
    if command -v curl >/dev/null 2>&1; then
        curl --fail --location "${url}" --output "${destination}"
    elif command -v wget >/dev/null 2>&1; then
        wget --output-document="${destination}" "${url}"
    else
        echo "Install curl or wget to download checkpoints." >&2
        exit 2
    fi
}

install_sam2() {
    clone_pinned \
        https://github.com/facebookresearch/sam2.git \
        "${third_party_dir}/sam2" \
        "${sam2_commit}"
    python -m pip install --no-build-isolation -e "${third_party_dir}/sam2"
    download \
        https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt \
        "${weights_dir}/sam2/sam2.1_hiera_small.pt"
}

install_sam2_large() {
    install_sam2
    download \
        https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
        "${weights_dir}/sam2/sam2.1_hiera_large.pt"
}

install_vggt() {
    clone_pinned \
        https://github.com/facebookresearch/vggt.git \
        "${third_party_dir}/vggt" \
        "${vggt_commit}"
    python -m pip install -e "${third_party_dir}/vggt"
    echo "VGGT weights are downloaded from Hugging Face on first use."
}

install_yolo() {
    mkdir -p "${weights_dir}/yolo"
    (
        cd "${weights_dir}/yolo"
        python -c "from ultralytics import YOLOWorld; YOLOWorld('yolov8s-worldv2.pt')"
    )
}

install_foundationpose() {
    clone_pinned \
        https://github.com/NVlabs/FoundationPose.git \
        "${third_party_dir}/FoundationPose" \
        "${foundationpose_commit}"
    docker pull wenbowen123/foundationpose
    docker tag wenbowen123/foundationpose foundationpose
    echo "Download the scorer/refiner weights listed in the official FoundationPose README."
}

if [[ $# -eq 0 ]]; then
    usage
    exit 2
fi

mkdir -p "${third_party_dir}" "${weights_dir}"
for component in "$@"; do
    case "${component}" in
        sam2) install_sam2 ;;
        sam2-large) install_sam2_large ;;
        vggt) install_vggt ;;
        yolo) install_yolo ;;
        foundationpose) install_foundationpose ;;
        all)
            install_sam2
            install_vggt
            install_yolo
            install_foundationpose
            ;;
        -h|--help) usage ;;
        *)
            echo "Unknown component: ${component}" >&2
            usage >&2
            exit 2
            ;;
    esac
done
