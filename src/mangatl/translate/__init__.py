"""Registry penerjemah. Penyedia baru: satu file di folder ini dan satu baris di bawah."""

from mangatl.registry import Registry
from mangatl.translate import anthropic, file, gemini
from mangatl.translate.base import TranslatorFactory
from mangatl.translate.openai_compatible import PRESETS, openai_compatible_factory

translators: Registry[TranslatorFactory] = Registry("penerjemah")
translators.register("kiro", file.create)
translators.register(gemini.NAME, gemini.create)
translators.register(anthropic.NAME, anthropic.create)
for _name, _preset in PRESETS.items():
    translators.register(_name, openai_compatible_factory(_name, _preset))
