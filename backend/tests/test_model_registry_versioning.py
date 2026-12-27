from app.services.model_registry_service import ModelRegistryService


def test_model_versions_increment_patch_number():
    assert ModelRegistryService._next_version([]) == "1.0.0"
    assert ModelRegistryService._next_version(
        ["1.0.0", "1.0.2", "1.0.1"]
    ) == "1.0.3"


def test_model_versions_ignore_legacy_labels_when_selecting_semver():
    assert ModelRegistryService._next_version(
        ["1.0.0-legacy-123", "2.1.4"]
    ) == "2.1.5"
