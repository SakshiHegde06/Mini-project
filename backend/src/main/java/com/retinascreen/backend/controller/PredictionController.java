package com.retinascreen.backend.controller;

import com.retinascreen.backend.dto.ApiResponse;
import com.retinascreen.backend.dto.PagedPredictionResponse;
import com.retinascreen.backend.dto.PredictionResponse;
import com.retinascreen.backend.service.PredictionService;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

@RestController
@RequestMapping("/api/predictions")
public class PredictionController {

    private final PredictionService predictionService;

    public PredictionController(PredictionService predictionService) {
        this.predictionService = predictionService;
    }

    @PostMapping(value = "/analyze", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<ApiResponse<PredictionResponse>> analyzeImage(
            @RequestParam(value = "image", required = false) MultipartFile image,
            @RequestParam(value = "file", required = false) MultipartFile file,
            @RequestParam("analysisType") String analysisType
    ) {
        MultipartFile uploadedFile = image != null ? image : file;
        PredictionResponse result = predictionService.analyzeAndSave(uploadedFile, analysisType);
        return ResponseEntity.ok(ApiResponse.ok("Analysis completed successfully", result));
    }

    @GetMapping
    public ResponseEntity<ApiResponse<PagedPredictionResponse>> getPredictions(
            @RequestParam(defaultValue = "0") int page,
            @RequestParam(defaultValue = "10") int size,
            @RequestParam(required = false) String analysisType
    ) {
        PagedPredictionResponse history = predictionService.getPredictions(page, size, analysisType);
        return ResponseEntity.ok(ApiResponse.ok("Predictions retrieved successfully", history));
    }

    @GetMapping("/{id}")
    public ResponseEntity<ApiResponse<PredictionResponse>> getPredictionById(@PathVariable String id) {
        PredictionResponse prediction = predictionService.getPredictionById(id);
        return ResponseEntity.ok(ApiResponse.ok("Prediction retrieved successfully", prediction));
    }
}
