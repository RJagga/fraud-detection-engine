package com.pm.decisionservice.rules;

import com.pm.decisionservice.model.ScoredTransaction;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.annotation.Order;
import org.springframework.stereotype.Component;
import java.util.List;

@Component
@Order(1)
public class HighAmountRule implements Rule {

    private final double threshold;

    public HighAmountRule(@Value("${rules.high-amount:10000}") double threshold) {
        this.threshold = threshold;
    }

    @Override
    public Decision apply(ScoredTransaction txn, Decision current, List<String> reasons) {
        if (current == Decision.APPROVE && txn.amt() >= threshold) {
            reasons.add("HIGH_AMOUNT: amt " + txn.amt() + " >= " + threshold + ", escalated to FLAG");
            return Decision.FLAG;
        }
        return current;
    }
}