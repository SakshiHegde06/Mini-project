package com.retinascreen.backend.controller;

import com.retinascreen.backend.dto.PagedPredictionResponse;
import com.retinascreen.backend.dto.PredictionResponse;
import com.retinascreen.backend.exception.GlobalExceptionHandler;
import com.retinascreen.backend.exception.InvalidAnalysisTypeException;
import com.retinascreen.backend.exception.InvalidFileException;
import com.retinascreen.backend.exception.MlServiceUnavailableException;
import com.retinascreen.backend.exception.PredictionNotFoundException;
import com.retinascreen.backend.model.AnalysisType;
import com.retinascreen.backend.service.PredictionService;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.context.annotation.Import;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;

import java.time.LocalDateTime;
import java.util.List;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

@WebMvcTest(PredictionController.class)
@Import(GlobalExceptionHandler.class)
class PredictionControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @MockitoBean
    private PredictionService predictionService;

    @Test
    void analyzeReturnsStructuredPredictionPayload() throws Exception {
        byte[] pngBytes = new byte[]{(byte) 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
        MockMultipartFile image = new MockMultipartFile("image", "retina.png", "image/png", pngBytes);

        PredictionResponse response = PredictionResponse.builder()
                .id("pred-123")
                .imageName("retina.png")
                .analysisType(AnalysisType.DME)
                .predictedClass(1)
                .predictedLabel("DME")
                .confidence(0.92)
                .predictionDate(LocalDateTime.of(2026, 11, 26, 10, 30, 0))
                .build();

        when(predictionService.analyzeAndSave(any(), eq("DME"))).thenReturn(response);

        mockMvc.perform(multipart("/api/predictions/analyze")
                        .file(image)
                        .param("analysisType", "DME"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.success").value(true))
                .andExpect(jsonPath("$.message").value("Analysis completed successfully"))
                .andExpect(jsonPath("$.data.id").value("pred-123"))
                .andExpect(jsonPath("$.data.analysisType").value("DME"))
                .andExpect(jsonPath("$.data.predictedClass").value(1))
                .andExpect(jsonPath("$.data.predictedLabel").value("DME"))
                .andExpect(jsonPath("$.data.confidence").value(0.92));
    }

    @Test
    void analyzeReturns400ForInvalidAnalysisType() throws Exception {
        MockMultipartFile image = new MockMultipartFile("image", "retina.jpg", "image/jpeg", new byte[]{1, 2, 3});
        when(predictionService.analyzeAndSave(any(), eq("UNKNOWN")))
                .thenThrow(new InvalidAnalysisTypeException("Invalid analysisType 'UNKNOWN'."));

        mockMvc.perform(multipart("/api/predictions/analyze")
                        .file(image)
                        .param("analysisType", "UNKNOWN"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.success").value(false))
                .andExpect(jsonPath("$.errorCode").value("INVALID_ANALYSIS_TYPE"));
    }

    @Test
    void analyzeReturns400ForInvalidFile() throws Exception {
        MockMultipartFile image = new MockMultipartFile("image", "empty.jpg", "image/jpeg", new byte[0]);
        when(predictionService.analyzeAndSave(any(), eq("DR")))
                .thenThrow(new InvalidFileException("Image file is required and must not be empty."));

        mockMvc.perform(multipart("/api/predictions/analyze")
                        .file(image)
                        .param("analysisType", "DR"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.success").value(false))
                .andExpect(jsonPath("$.errorCode").value("INVALID_FILE"));
    }

    @Test
    void analyzeReturns503WhenMlServiceIsUnavailable() throws Exception {
        MockMultipartFile image = new MockMultipartFile("image", "retina.jpg", "image/jpeg", new byte[]{1, 2, 3});
        when(predictionService.analyzeAndSave(any(), eq("DME")))
                .thenThrow(new MlServiceUnavailableException("ML inference service is unreachable or timed out."));

        mockMvc.perform(multipart("/api/predictions/analyze")
                        .file(image)
                        .param("analysisType", "DME"))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.success").value(false))
                .andExpect(jsonPath("$.errorCode").value("ML_SERVICE_UNAVAILABLE"));
    }

    @Test
    void getPredictionsReturnsPagedHistory() throws Exception {
        PredictionResponse item = PredictionResponse.builder()
                .id("pred-1")
                .imageName("eye1.jpg")
                .analysisType(AnalysisType.DR)
                .predictedClass(0)
                .predictedLabel("Non-referable DR")
                .confidence(0.95)
                .predictionDate(LocalDateTime.of(2026, 11, 26, 10, 0, 0))
                .build();

        PagedPredictionResponse paged = PagedPredictionResponse.builder()
                .items(List.of(item))
                .page(0)
                .size(10)
                .totalElements(1)
                .totalPages(1)
                .hasNext(false)
                .hasPrevious(false)
                .build();

        when(predictionService.getPredictions(0, 10, null)).thenReturn(paged);

        mockMvc.perform(get("/api/predictions"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.success").value(true))
                .andExpect(jsonPath("$.data.items[0].id").value("pred-1"))
                .andExpect(jsonPath("$.data.totalElements").value(1));
    }

    @Test
    void getPredictionByIdReturns404WhenMissing() throws Exception {
        when(predictionService.getPredictionById("missing-id"))
                .thenThrow(new PredictionNotFoundException("missing-id"));

        mockMvc.perform(get("/api/predictions/missing-id"))
                .andExpect(status().isNotFound())
                .andExpect(jsonPath("$.success").value(false))
                .andExpect(jsonPath("$.errorCode").value("PREDICTION_NOT_FOUND"));
    }
}
