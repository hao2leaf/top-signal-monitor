"""Optional post-hoc closing-level reset. The granting L2 tape is preserved."""


def reset_below_sma200(state, close, sma200, on_disarm=None):
    if close < sma200:
        if on_disarm is not None and state.get("armed"):
            on_disarm(
                {
                    "armed_since": state.get("armed_since"),
                    "level": state.get("current_level", 0),
                    "signals": list(state.get("armed_signals", [])),
                    "close": float(close),
                    "sma200": float(sma200),
                }
            )
        state.update(current_level=0, armed=False, armed_since=None, armed_signals=[])
        state.pop("armed_last_hot", None)
        if "l3_eligible" in state:
            state["l3_eligible"] = False
            state.pop("l3_eligible_since", None)
        return True
    return False


def validate_l3_policy(config):
    if type(config.get("level_reset_below_sma200", False)) is not bool:
        raise ValueError("level_reset_below_sma200 must be true or false")
    if config.get("l3_alert_mode", "all") not in ("all", "cluster_or_fill"):
        raise ValueError("l3_alert_mode must be all or cluster_or_fill")
