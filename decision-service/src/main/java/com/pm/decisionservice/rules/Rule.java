package com.pm.decisionservice.rules;

import com.pm.decisionservice.model.ScoredTransaction;
import java.util.List;

public interface Rule {
    /** Returns the (possibly changed) decision. Add a reason if you change it. */
    Decision apply(ScoredTransaction txn, Decision current, List<String> reasons);
}