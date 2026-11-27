package com.retinascreen.backend.service;

import com.retinascreen.backend.client.FastApiClient;
import com.retinascreen.backend.dto.FastApiPredictionResponse;
import com.retinascreen.backend.dto.PredictionResponse;
import com.retinascreen.backend.exception.DatabaseOperationException;
import com.retinascreen.backend.exception.PredictionNotFoundException;
import com.retinascreen.backend.model.AnalysisType;
import com.retinascreen.backend.model.Prediction;
import com.retinascreen.backend.repository.PredictionRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.dao.DataAccessResourceFailureException;
import org.springframework.mock.web.MockMultipartFile;

import java.time.LocalDateTime;
import java.util.Optional;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class PredictionServiceTest {

    @Mock
    private FileValidationService fileValidationService;

    @Mock
    private ImageStorageService imageStorageService;

    @Mock
    private FastApiClient fastApiClient;

    @Mock
    private PredictionRepository predictionRepository;

    private PredictionService predictionService;

    @BeforeEach
    void setUp() {
        predictionService = new PredictionService(
                fileValidationService,
                imageStorageService,
                fastApiClient,
                predictionRepository
        );
    }

    @Test
    void analyzeAndSaveStoresPredictionAndReturnsDto() {
        byte[] bytes = new byte[]{1, 2, 3};
        MockMultipartFile file = new MockMultipartFile("image", "retina.jpg", "image/jpeg", bytes);

        when(fileValidationService.validateAndReadBytes(file)).thenReturn(bytes);
        when(fileValidationService.sanitizeFilename("retina.jpg")).thenReturn("retina.jpg");
        when(fastApiClient.predict(bytes, "retina.jpg", "image/jpeg", AnalysisType.DME))
                .thenReturn(new FastApiPredictionResponse(1, "DME", 0.92));
        when(imageStorageService.storeIfEnabled(bytes, "retina.jpg")).thenReturn("./uploads/test.jpg");
        when(predictionRepository.save(any(Prediction.class))).thenAnswer(invocation -> {
            Prediction p = invocation.getArgument(0);
            p.setId("mongo-1");
            return p;
        });

        PredictionResponse response = predictionService.analyzeAndSave(file, "dme");

        assertThat(response.getId()).isEqualTo("mongo-1");
        assertThat(response.getAnalysisType()).isEqualTo(AnalysisType.DME);
        assertThat(response.getPredictedClass()).isEqualTo(1);
        assertThat(response.getPredictedLabel()).isEqualTo("DME");
        assertThat(response.getConfidence()).isEqualTo(0.92);
        assertThat(response.getImagePath()).isEqualTo("./uploads/test.jpg");
    }

    @Test
    void analyzeAndSaveWrapsMongoFailureInDatabaseOperationException() {
        byte[] bytes = new byte[]{1, 2, 3};
        MockMultipartFile file = new MockMultipartFile("image", "retina.jpg", "image/jpeg", bytes);

        when(fileValidationService.validateAndReadBytes(file)).thenReturn(bytes);
        when(fileValidationService.sanitizeFilename("retina.jpg")).thenReturn("retina.jpg");
        when(fastApiClient.predict(eq(bytes), eq("retina.jpg"), eq("image/jpeg"), eq(AnalysisType.DR)))
                .thenReturn(new FastApiPredictionResponse(0, "No DR", 0.91));
        when(predictionRepository.save(any(Prediction.class)))
                .thenThrow(new DataAccessResourceFailureException("Mongo down"));

        assertThatThrownBy(() -> predictionService.analyzeAndSave(file, "DR"))
                .isInstanceOf(DatabaseOperationException.class);
    }

    @Test
    void getPredictionByIdReturnsPredictionOrThrowsNotFound() {
        Prediction prediction = Prediction.builder()
                .id("abc")
                .imageName("eye.png")
                .analysisType(AnalysisType.DR)
                .predictedClass(1)
                .predictedLabel("Referable DR")
                .confidence(0.88)
                .predictionDate(LocalDateTime.now())
                .build();

        when(predictionRepository.findById("abc")).thenReturn(Optional.of(prediction));
        when(predictionRepository.findById("missing")).thenReturn(Optional.empty());

        assertThat(predictionService.getPredictionById("abc").getPredictedLabel())
                .isEqualTo("Referable DR");
        assertThatThrownBy(() -> predictionService.getPredictionById("missing"))
                .isInstanceOf(PredictionNotFoundException.class);
    }
}
