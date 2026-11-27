package com.retinascreen.backend.dto;

import com.fasterxml.jackson.annotation.JsonFormat;
import com.fasterxml.jackson.annotation.JsonInclude;
import com.retinascreen.backend.model.AnalysisType;
import com.retinascreen.backend.model.Prediction;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;
import lombok.NoArgsConstructor;

import java.time.LocalDateTime;
import java.util.Map;

@Getter
@Builder
@NoArgsConstructor
@AllArgsConstructor
@JsonInclude(JsonInclude.Include.NON_NULL)
public class PredictionResponse {

    private String id;
    private String imageName;
    private AnalysisType analysisType;
    private Integer predictedClass;
    private String predictedLabel;
    private Double confidence;
    private Map<String, Double> classProbabilities;

    @JsonFormat(pattern = "yyyy-MM-dd'T'HH:mm:ss")
    private LocalDateTime predictionDate;

    private String imagePath;
    private String gradcamImage;
    private String gradcamLayer;
    private Integer gradcamTargetClass;
    private String decision;
    private Double qualityGoodProb;
    private Boolean qualityIsGood;
    private Double rdrProb;
    private Boolean rdrPositive;
    private Double dmeProb;
    private Boolean dmePositive;

    public static PredictionResponse fromEntity(Prediction prediction) {
        return PredictionResponse.builder()
                .id(prediction.getId())
                .imageName(prediction.getImageName())
                .analysisType(prediction.getAnalysisType())
                .predictedClass(prediction.getPredictedClass())
                .predictedLabel(prediction.getPredictedLabel())
                .confidence(prediction.getConfidence())
                .classProbabilities(prediction.getClassProbabilities())
                .predictionDate(prediction.getPredictionDate())
                .imagePath(prediction.getImagePath())
                .build();
    }
}
