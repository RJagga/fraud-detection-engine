package com.pm.decisionservice.rules;

import com.pm.decisionservice.model.ScoredTransaction;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.annotation.Order;
import org.springframework.stereotype.Component;
import java.util.List;

@Component
@Order(2)
public class SmallAmountCapRule implements Rule {

    private final double smallAmount;
    private final double neverDowngradeAbove;

    public SmallAmountCapRule(
            @Value("${rules.small-amount:5}") double smallAmount,
            @Value("${rules.never-downgrade-above:0.995}") double neverDowngradeAbove) {
        this.smallAmount = smallAmount;
        this.neverDowngradeAbove = neverDowngradeAbove;
    }

    @Override
    public Decision apply(ScoredTransaction txn, Decision current, List<String> reasons) {
        if (current == Decision.BLOCK
                && txn.amt() < smallAmount
                && txn.riskScore() < neverDowngradeAbove) {
            reasons.add("SMALL_AMOUNT_CAP: amt " + txn.amt() + " < " + smallAmount + ", downgraded to FLAG");
            return Decision.FLAG;
        }
        return current;
    }
}