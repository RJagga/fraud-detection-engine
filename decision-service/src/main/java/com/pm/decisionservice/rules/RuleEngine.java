package com.pm.decisionservice.rules;

import com.pm.decisionservice.model.ScoredTransaction;
import org.springframework.stereotype.Service;
import java.util.ArrayList;
import java.util.List;

@Service
public class RuleEngine {

    private final List<Rule> rules;   // Spring injects them in @Order sequence

    public RuleEngine(List<Rule> rules) {
        this.rules = rules;
    }

    public DecisionResult evaluate(ScoredTransaction txn) {
        Decision ml = Decision.valueOf(txn.decision());
        Decision current = ml;
        List<String> reasons = new ArrayList<>();

        for (Rule rule : rules) {
            current = rule.apply(txn, current, reasons);
        }
        return new DecisionResult(txn.txnId(), ml, current, reasons);
    }
}