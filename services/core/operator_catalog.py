"""Registers every forensic model adapter with the core registry.

Importing this module wires the whole operator catalogue:

    trufor, mvssnet, psccnet, fft, wavelet, noise, effort, npr, univfd,
    deepfakebench, optical_flow, temporal_consistency,
    rppg, pyvhr,
    aasist, spectrogram
"""

from __future__ import annotations

from services.core.logging import get_logger
from services.core.registry import register

logger = get_logger(__name__)


def register_all() -> None:
    from services.audio_forensics.aasist_adapter import AASISTAdapter
    from services.audio_forensics.lfcc_resnet import LFCCAudioAdapter
    from services.audio_forensics.spectrogram_adapter import SpectrogramAdapter
    from services.image_forensics.effort_adapter import EffortAdapter
    from services.image_forensics.catnet_adapter import CatNetAdapter
    from services.image_forensics.compression_history import CompressionHistoryAdapter
    from services.image_forensics.fas_adapter import FASNetAdapter
    from services.image_forensics.fft_analyzer import FFTAnalyzerAdapter
    from services.image_forensics.mvss_adapter import MVSSNetAdapter
    from services.image_forensics.noise_analyzer import NoiseAnalyzerAdapter
    from services.image_forensics.npr_adapter import NPRAdapter
    from services.image_forensics.pscc_adapter import PSCCNetAdapter
    from services.image_forensics.spec_clip_adapter import SpecCLIPAdapter
    from services.image_forensics.trufor_adapter import TruForAdapter
    from services.image_forensics.univfd_adapter import UnivFDAdapter
    from services.image_forensics.wavelet_analyzer import WaveletAnalyzerAdapter
    from services.physiological.nfi_rppg_adapter import NFIRPPGAdapter
    from services.physiological.pyvhr_adapter import PyVHRAdapter
    from services.video_forensics.deepfakebench_adapter import DeepfakeBenchAdapter
    from services.video_forensics.optical_flow import OpticalFlowAdapter
    from services.video_forensics.temporal_adapter import TemporalConsistencyAdapter
    from services.video_forensics.temporal_face_net import VideoTemporalAdapter

    register("trufor", TruForAdapter)
    register("fasnet", FASNetAdapter)
    register("mvssnet", MVSSNetAdapter)
    register("psccnet", PSCCNetAdapter)
    register("catnet", CatNetAdapter)
    register("compression", CompressionHistoryAdapter)
    register("fft", FFTAnalyzerAdapter)
    register("wavelet", WaveletAnalyzerAdapter)
    register("noise", NoiseAnalyzerAdapter)
    register("effort", EffortAdapter)
    register("spec_clip", SpecCLIPAdapter)
    register("npr", NPRAdapter)
    register("univfd", UnivFDAdapter)

    register("deepfakebench", DeepfakeBenchAdapter)
    register("video_temporal", VideoTemporalAdapter)
    register("optical_flow", OpticalFlowAdapter)
    register("temporal_consistency", TemporalConsistencyAdapter)

    register("rppg", NFIRPPGAdapter)
    register("pyvhr", PyVHRAdapter)

    register("aasist", AASISTAdapter)
    register("lfcc_audio", LFCCAudioAdapter)
    register("spectrogram", SpectrogramAdapter)

    logger.info("registered forensic adapters")


register_all()
