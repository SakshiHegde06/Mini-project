package com.retinascreen.backend.service;

import com.retinascreen.backend.client.FastApiClient;
import com.retinascreen.backend.dto.FastApiPredictionResponse;
import com.retinascreen.backend.dto.PagedPredictionResponse;
import com.retinascreen.backend.dto.PredictionResponse;
import com.retinascreen.backend.exception.DatabaseOperationException;
import com.retinascreen.backend.exception.PredictionNotFoundException;
import com.retinascreen.backend.model.AnalysisType;
import com.retinascreen.backend.model.Prediction;
import com.retinascreen.backend.repository.PredictionRepository;
import lombok.extern.slf4j.Slf4j;
import org.springframework.dao.DataAccessException;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.domain.Pageable;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.time.LocalDateTime;
import java.util.List;

@Slf4j
@Service
public class PredictionService {

    private static final int MAX_PAGE_SIZE = 100;

    private final FileValidationService fileValidationService;
    private final ImageStorageService imageStorageService;
    private final FastApiClient fastApiClient;
    private final PredictionRepository predictionRepository;

    public PredictionService(
            FileValidationService fileValidationService,
            ImageStorageService imageStorageService,
            FastApiClient fastApiClient,
            PredictionRepository predictionRepository
    ) {
        this.fileValidationService = fileValidationService;
        this.imageStorageService = imageStorageService;
        this.fastApiClient = fastApiClient;
        this.predictionRepository = predictionRepository;
    }

    /**
     * Validates an uploaded retinal image, forwards it to FastAPI for DME or DR inference,
     * persists the resulting metadata in MongoDB, and returns the structured prediction DTO.
     */
    public PredictionResponse analyzeAndSave(MultipartFile file, String rawAnalysisType) {
        AnalysisType analysisType = AnalysisType.fromString(rawAnalysisType);
        byte[] imageBytes = fileValidationService.validateAndReadBytes(file);
        String cleanImageName = fileValidationService.sanitizeFilename(file.getOriginalFilename());

        FastApiPredictionResponse mlResult = fastApiClient.predict(
                imageBytes,
                cleanImageName,
                file.getContentType(),
                analysisType
        );

        String storedPath = imageStorageService.storeIfEnabled(imageBytes, cleanImageName);

        Prediction prediction = Prediction.builder()
                .imageName(cleanImageName)
                .analysisType(analysisType)
                .predictedClass(mlResult.getPredictedClass())
                .predictedLabel(mlResult.getPredictedLabel())
                .confidence(mlResult.getConfidence())
                .classProbabilities(mlResult.getClassProbabilities())
                .predictionDate(LocalDateTime.now())
                .imagePath(storedPath)
                .decision(mlResult.getDecision())
                .qualityGoodProb(mlResult.getQualityGoodProb())
                .qualityIsGood(mlResult.getQualityIsGood())
                .rdrProb(mlResult.getRdrProb())
                .rdrPositive(mlResult.getRdrPositive())
                .drPositive(mlResult.getDrPositive())
                .drClass(mlResult.getDrClass())
                .drClassLabel(mlResult.getDrClassLabel())
                .drSeverity(mlResult.getDrSeverity())
                .drSeverityProbabilities(mlResult.getDrSeverityProbabilities())
                .drStagingSource(mlResult.getDrStagingSource())
                .dmeProb(mlResult.getDmeProb())
                .dmePositive(mlResult.getDmePositive())
                .build();

        try {
            Prediction saved = predictionRepository.save(prediction);
            log.info("Saved {} prediction {} (label={}, confidence={})",
                    analysisType, saved.getId(), saved.getPredictedLabel(), saved.getConfidence());
            return PredictionResponse.builder()
                    .id(saved.getId())
                    .imageName(saved.getImageName())
                    .analysisType(saved.getAnalysisType())
                    .predictedClass(saved.getPredictedClass())
                    .predictedLabel(saved.getPredictedLabel())
                    .confidence(saved.getConfidence())
                    .classProbabilities(saved.getClassProbabilities())
                    .predictionDate(saved.getPredictionDate())
                    .imagePath(saved.getImagePath())
                    .gradcamImage(mlResult.getGradcamImage())
                    .gradcamLayer(mlResult.getGradcamLayer())
                    .gradcamTargetClass(mlResult.getGradcamTargetClass())
                    .decision(saved.getDecision())
                    .qualityGoodProb(saved.getQualityGoodProb())
                    .qualityIsGood(saved.getQualityIsGood())
                    .rdrProb(saved.getRdrProb())
                    .rdrPositive(saved.getRdrPositive())
                    .drPositive(saved.getDrPositive())
                    .drClass(saved.getDrClass())
                    .drClassLabel(saved.getDrClassLabel())
                    .drSeverity(saved.getDrSeverity())
                    .drSeverityProbabilities(saved.getDrSeverityProbabilities())
                    .drStagingSource(saved.getDrStagingSource())
                    .dmeProb(saved.getDmeProb())
                    .dmePositive(saved.getDmePositive())
                    .build();
        } catch (DataAccessException ex) {
            throw new DatabaseOperationException("Failed to save prediction to MongoDB.", ex);
        }
    }

    /**
     * Retrieves paginated prediction history ordered newest-first, optionally filtered by analysis type.
     */
    public PagedPredictionResponse getPredictions(int page, int size, String rawAnalysisType) {
        int safePage = Math.max(0, page);
        int safeSize = Math.min(Math.max(1, size), MAX_PAGE_SIZE);
        Pageable pageable = PageRequest.of(safePage, safeSize);

        try {
            Page<Prediction> resultPage;
            if (rawAnalysisType != null && !rawAnalysisType.isBlank()) {
                AnalysisType filterType = AnalysisType.fromString(rawAnalysisType);
                resultPage = predictionRepository.findByAnalysisTypeOrderByPredictionDateDesc(
                        filterType,
                        pageable
                );
            } else {
                resultPage = predictionRepository.findAllByOrderByPredictionDateDesc(pageable);
            }

            List<PredictionResponse> items = resultPage.getContent()
                    .stream()
                    .map(PredictionResponse::fromEntity)
                    .toList();

            return PagedPredictionResponse.builder()
                    .items(items)
                    .page(resultPage.getNumber())
                    .size(resultPage.getSize())
                    .totalElements(resultPage.getTotalElements())
                    .totalPages(resultPage.getTotalPages())
                    .hasNext(resultPage.hasNext())
                    .hasPrevious(resultPage.hasPrevious())
                    .build();
        } catch (DataAccessException ex) {
            throw new DatabaseOperationException("Failed to retrieve predictions from MongoDB.", ex);
        }
    }

    /**
     * Retrieves a single prediction record by its MongoDB document ID.
     */
    public PredictionResponse getPredictionById(String id) {
        if (id == null || id.isBlank()) {
            throw new IllegalArgumentException("Prediction id must not be blank.");
        }
        try {
            Prediction prediction = predictionRepository.findById(id)
                    .orElseThrow(() -> new PredictionNotFoundException(id));
            return PredictionResponse.fromEntity(prediction);
        } catch (DataAccessException ex) {
            throw new DatabaseOperationException("Failed to retrieve prediction from MongoDB.", ex);
        }
    }
}
