package com.retinascreen.backend.model;

import com.retinascreen.backend.exception.InvalidAnalysisTypeException;

import java.util.Locale;

public enum AnalysisType {
    DME,
    DR,
    DR_UWF,
    DETAILED_PIPELINE;

    public static AnalysisType fromString(String rawValue) {
        if (rawValue == null || rawValue.isBlank()) {
            throw new InvalidAnalysisTypeException(
                    "Analysis type is required and must be 'DME', 'DR', 'DR_UWF', or 'DETAILED_PIPELINE'."
            );
        }
        String normalized = rawValue.trim().toUpperCase(Locale.ROOT);
        for (AnalysisType type : values()) {
            if (type.name().equals(normalized)) {
                return type;
            }
        }
        throw new InvalidAnalysisTypeException(
                "Invalid analysisType '" + rawValue + "'. Supported values are: DME, DR, DR_UWF, DETAILED_PIPELINE."
        );
    }
}
