package com.pm.decisionservice.model;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.Map;

@JsonIgnoreProperties(ignoreUnknown = true)
public record ScoredTransaction(
        @JsonProperty("txn_id") String txnId,
        @JsonProperty("amt") double amt,
        @JsonProperty("risk_score") double riskScore,
        @JsonProperty("risk_label") String riskLabel,
        @JsonProperty("decision") String decision,
        @JsonProperty("explanation") Map<String, Double> explanation,
        @JsonProperty("ground_truth") Integer groundTruth
) {}