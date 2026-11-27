package com.retinascreen.backend.dto;

import com.fasterxml.jackson.annotation.JsonAlias;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;

/**
 * Expected ML inference payload returned by the Python FastAPI service.
 * Accepts common snake_case and camelCase field names without inventing defaults.
 */
@Getter
@Setter
@Builder
@NoArgsConstructor
@AllArgsConstructor
@JsonIgnoreProperties(ignoreUnknown = true)
public class FastApiPredictionResponse {

    @JsonAlias({"predicted_class", "class_id", "classIndex"})
    private Integer predictedClass;

    @JsonAlias({"predicted_label", "label", "prediction"})
    private String predictedLabel;

    @JsonAlias({"confidence_score", "score", "probability"})
    private Double confidence;
}
