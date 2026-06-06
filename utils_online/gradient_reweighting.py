import torch


HYBRID_RPROP_PARAM_MODES = {
    "learnedD_rprop_param",
    "learnedD+rprop_param",
}


def init_gradient_reweight_state():
    return {
        "weights": {},
        "learned_weights": {},
        "rprop_weights": {},
        "prev_grad": {},
        "m": {},
        "v": {},
        "layer_weights": {},
    }


def use_gradient_reweighting(mode):
    return mode not in (None, "", "none")


def apply_gradient_reweighting(
    named_parameters,
    state,
    mode,
    step,
    hypergrad_lr=0.0,
    clamp=1000.0,
    beta1=0.9,
    beta2=0.999,
    eta_plus=1.2,
    eta_minus=0.5,
    min_weight=1e-3,
    filter_fn=None,
    eps=1e-8,
):
    if not use_gradient_reweighting(mode):
        return {}

    logs = {}
    bias_step = max(int(step), 1)

    for name, param in named_parameters:
        grad = param.grad
        if grad is None:
            continue
        if filter_fn is not None and not filter_fn(name, param):
            continue

        raw_grad = grad.detach().clone()
        log_name = name.replace(".", "_")

        if mode in {"learned", "learnedD"}:
            if name in state["weights"]:
                state["m"][name] = beta1 * state["m"][name] + (1 - beta1) * raw_grad
                state["v"][name] = beta2 * state["v"][name] + (1 - beta2) * (raw_grad ** 2)
                m_hat = state["m"][name] / (1 - beta1 ** bias_step)
                v_hat = state["v"][name] / (1 - beta2 ** bias_step)
                adapted_grad = m_hat / (torch.sqrt(v_hat) + eps)

                state["weights"][name] = state["weights"][name] + hypergrad_lr * adapted_grad * state["prev_grad"][name]
                state["weights"][name] = torch.clamp(state["weights"][name], 0.0, clamp)
                param.grad.mul_(state["weights"][name])
                logs[f"grad_weight/{log_name}"] = state["weights"][name].mean().item()
            else:
                state["weights"][name] = torch.ones_like(raw_grad)
                state["m"][name] = torch.zeros_like(raw_grad)
                state["v"][name] = torch.zeros_like(raw_grad)

            state["prev_grad"][name] = raw_grad
            continue

        if mode in HYBRID_RPROP_PARAM_MODES:
            if name in state["learned_weights"]:
                state["m"][name] = beta1 * state["m"][name] + (1 - beta1) * raw_grad
                state["v"][name] = beta2 * state["v"][name] + (1 - beta2) * (raw_grad ** 2)
                m_hat = state["m"][name] / (1 - beta1 ** bias_step)
                v_hat = state["v"][name] / (1 - beta2 ** bias_step)
                adapted_grad = m_hat / (torch.sqrt(v_hat) + eps)

                learned_weight = state["learned_weights"][name] + hypergrad_lr * adapted_grad * state["prev_grad"][name]
                learned_weight = torch.clamp(learned_weight, 0.0, clamp)
                state["learned_weights"][name] = learned_weight

                sign_product = raw_grad * state["prev_grad"][name]
                rprop_weight = state["rprop_weights"][name]
                rprop_weight = torch.where(sign_product > 0, rprop_weight * eta_plus, rprop_weight)
                rprop_weight = torch.where(sign_product < 0, rprop_weight * eta_minus, rprop_weight)
                rprop_weight = torch.clamp(rprop_weight, min_weight, clamp)
                state["rprop_weights"][name] = rprop_weight

                combined_weight = learned_weight * rprop_weight
                param.grad.mul_(combined_weight)
                logs[f"grad_weight/{log_name}"] = combined_weight.mean().item()
                logs[f"grad_weight_learned/{log_name}"] = learned_weight.mean().item()
                logs[f"grad_weight_rprop/{log_name}"] = rprop_weight.mean().item()
            else:
                state["learned_weights"][name] = torch.ones_like(raw_grad)
                state["rprop_weights"][name] = torch.ones_like(raw_grad)
                state["m"][name] = torch.zeros_like(raw_grad)
                state["v"][name] = torch.zeros_like(raw_grad)

            state["prev_grad"][name] = raw_grad
            continue

        if mode == "rprop_param":
            if name in state["weights"]:
                sign_product = raw_grad * state["prev_grad"][name]
                weight = state["weights"][name]
                weight = torch.where(sign_product > 0, weight * eta_plus, weight)
                weight = torch.where(sign_product < 0, weight * eta_minus, weight)
                weight = torch.clamp(weight, min_weight, clamp)
                state["weights"][name] = weight
                param.grad.mul_(weight)
                logs[f"grad_weight/{log_name}"] = weight.mean().item()
            else:
                state["weights"][name] = torch.ones_like(raw_grad)

            state["prev_grad"][name] = raw_grad
            continue

        if mode == "rprop_layer":
            if name in state["layer_weights"]:
                sign_score = torch.sum(raw_grad * state["prev_grad"][name]).item()
                weight = state["layer_weights"][name]
                if sign_score > 0:
                    weight *= eta_plus
                elif sign_score < 0:
                    weight *= eta_minus
                weight = float(min(max(weight, min_weight), clamp))
                state["layer_weights"][name] = weight
                param.grad.mul_(weight)
                logs[f"grad_weight/{log_name}"] = weight
            else:
                state["layer_weights"][name] = 1.0

            state["prev_grad"][name] = raw_grad
            continue

        raise ValueError("Unknown gradient reweighting mode: {}".format(mode))

    return logs
