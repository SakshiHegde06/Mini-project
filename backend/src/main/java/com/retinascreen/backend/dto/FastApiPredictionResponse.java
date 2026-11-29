package com.retinascreen.backend.dto;

import com.fasterxml.jackson.annotation.JsonAlias;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;

import java.util.Map;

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

    @JsonAlias({"class_probabilities", "probabilities"})
    private Map<String, Double> classProbabilities;

    @JsonAlias({"gradcam_image"})
    private String gradcamImage;

    @JsonAlias({"gradcam_layer"})
    private String gradcamLayer;

    @JsonAlias({"gradcam_target_class"})
    private Integer gradcamTargetClass;

    private String decision;

    @JsonAlias({"quality_good_prob"})
    private Double qualityGoodProb;

    @JsonAlias({"quality_is_good"})
    private Boolean qualityIsGood;

    @JsonAlias({"rdr_prob"})
    private Double rdrProb;

    @JsonAlias({"rdr_positive"})
    private Boolean rdrPositive;

    @JsonAlias({"dr_positive"})
    private Boolean drPositive;

    @JsonAlias({"dr_class"})
    private Integer drClass;

    @JsonAlias({"dr_class_label"})
    private String drClassLabel;

    @JsonAlias({"dr_severity"})
    private String drSeverity;

    @JsonAlias({"dr_severity_probabilities"})
    private Map<String, Double> drSeverityProbabilities;

    @JsonAlias({"dr_staging_source"})
    private String drStagingSource;

    @JsonAlias({"dme_prob"})
    private Double dmeProb;

    @JsonAlias({"dme_positive"})
    private Boolean dmePositive;
}
