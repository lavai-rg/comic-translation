"""Registry exporter. Format keluaran baru: satu file di folder ini dan satu baris di bawah."""

from mangatl.exporters.base import Exporter
from mangatl.exporters.cbz import CbzExporter
from mangatl.exporters.folder import FolderExporter
from mangatl.registry import Registry

exporters: Registry[Exporter] = Registry("format keluaran")
exporters.register("cbz", CbzExporter())
exporters.register("folder", FolderExporter())
