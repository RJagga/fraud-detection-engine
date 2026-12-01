package com.pm.decisionservice.consumer;

import com.pm.decisionservice.rules.DecisionResult;
import com.pm.decisionservice.rules.RuleEngine;
import com.pm.decisionservice.model.ScoredTransaction;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.support.Acknowledgment;
import org.springframework.stereotype.Component;
import tools.jackson.databind.json.JsonMapper;

@Component
public class ScoredTransactionListener {

    private static final Logger log = LoggerFactory.getLogger(ScoredTransactionListener.class);
    private final JsonMapper mapper;
    private final RuleEngine ruleEngine;

    public ScoredTransactionListener(JsonMapper mapper, RuleEngine ruleEngine) {
        this.mapper = mapper;
        this.ruleEngine = ruleEngine;
    }

    @KafkaListener(topics = "transactions.scored")
    public void onMessage(String payload, Acknowledgment ack) {
        ScoredTransaction txn = mapper.readValue(payload, ScoredTransaction.class);
        DecisionResult result = ruleEngine.evaluate(txn);

        log.info("txn={} score={} ml={} final={} reasons={}",
                txn.txnId(), txn.riskScore(),
                result.mlDecision(), result.finalDecision(), result.reasons());

        ack.acknowledge();
    }
}