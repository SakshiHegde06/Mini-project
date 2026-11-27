package com.retinascreen.backend.exception;

public class PredictionNotFoundException extends RuntimeException {
    public PredictionNotFoundException(String id) {
        super("Prediction not found with id: " + id);
    }
}
