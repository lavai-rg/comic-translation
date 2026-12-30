"""Registry detektor. Detektor baru: satu file di folder ini dan satu baris di bawah."""

from mangatl.detect.base import Detector
from mangatl.detect.rtdetr import RtDetrDetector
from mangatl.registry import Registry

detectors: Registry[Detector] = Registry("detektor")
detectors.register("rtdetr-ogkalu", RtDetrDetector())
