package com.retinascreen.backend.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;
import org.springframework.data.annotation.Id;
import org.springframework.data.mongodb.core.index.Indexed;
import org.springframework.data.mongodb.core.mapping.Document;

import java.time.LocalDateTime;
import java.util.Map;

@Getter
@Setter
@Builder
@NoArgsConstructor
@AllArgsConstructor
@Document(collection = "predictions")
public class Prediction {

    @Id
    private String id;

    private String imageName;

    @Indexed
    private AnalysisType analysisType;

    private Integer predictedClass;

    private String predictedLabel;

    private Double confidence;

    private Map<String, Double> classProbabilities;

    @Indexed
    private LocalDateTime predictionDate;

    private String imagePath;

    private String decision;
    private Double qualityGoodProb;
    private Boolean qualityIsGood;
    private Double rdrProb;
    private Boolean rdrPositive;
    private Boolean drPositive;
    private Integer drClass;
    private String drClassLabel;
    private String drSeverity;
    private Map<String, Double> drSeverityProbabilities;
    private String drStagingSource;
    private Double dmeProb;
    private Boolean dmePositive;
}
