from importlib import import_module


SUPPORTED_METHODS = {
    "l2p_online": "models_online.l2p_online",
    "dualprompt_online": "models_online.dualprompt_online",
    "coda_prompt_online": "models_online.coda_prompt_online",
    "convprompt_online": "models_online.convprompt_online",
    "mvp": "models_online.mvp",
}


def get_model(model_name, args):
    name = model_name.lower()
    if name not in SUPPORTED_METHODS:
        supported = ", ".join(sorted(SUPPORTED_METHODS))
        raise ValueError(
            "Unsupported method '{}'. This release exposes only the paper methods: {}.".format(
                model_name, supported
            )
        )

    module = import_module(SUPPORTED_METHODS[name])
    return module.Learner(args)
