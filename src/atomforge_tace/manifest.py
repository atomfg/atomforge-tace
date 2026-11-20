from atomforge_core.registry.model_manifest import ModelManifest

# The entry point in pyproject.toml targets this object. Components are
# referenced by "module:attr" strings, so registering the plugin imports nothing
# heavy.
tace_manifest = ModelManifest(
    kind="tace",
    model_spec="atomforge_tace.spec:TACE",
    executor_cls="atomforge_tace.executor:TACEExecutor",
    supported_properties="atomforge_tace.definitions:TACESupportedProperties",
    environment_factory_cls="atomforge_tace.environment:TACEEnvironmentFactory",
    metadata="atomforge_tace.definitions:TACEMetadata",
    resource_capabilities="atomforge_tace.definitions:TACEResourceCapabilities",
    distribution=["atomforge_tace"],
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
)
