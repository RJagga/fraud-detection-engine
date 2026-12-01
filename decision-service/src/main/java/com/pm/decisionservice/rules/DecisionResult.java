package com.pm.decisionservice.rules;

import java.util.List;

public record DecisionResult(
        String txnId,
        Decision mlDecision,
        Decision finalDecision,
        List<String> reasons
) {}