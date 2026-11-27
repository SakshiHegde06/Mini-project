package com.retinascreen.backend.client;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.retinascreen.backend.config.AppProperties;
import com.retinascreen.backend.dto.FastApiPredictionResponse;
import com.retinascreen.backend.exception.InvalidFileException;
import com.retinascreen.backend.exception.MlServiceUnavailableException;
import com.retinascreen.backend.model.AnalysisType;
import lombok.extern.slf4j.Slf4j;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.ContentDisposition;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestClientResponseException;

@Slf4j
@Component
public class FastApiClient {

    private final RestClient fastApiRestClient;
    private final AppProperties appProperties;
    private final ObjectMapper objectMapper;

    public FastApiClient(
            RestClient fastApiRestClient,
            AppProperties appProperties,
            ObjectMapper objectMapper
    ) {
        this.fastApiRestClient = fastApiRestClient;
        this.appProperties = appProperties;
        this.objectMapper = objectMapper;
    }

    /**
     * Forwards the retinal image and analysis type to the model-specific FastAPI endpoint.
     */
    public FastApiPredictionResponse predict(
            byte[] imageBytes,
            String originalFilename,
            String contentType,
            AnalysisType analysisType
    ) {
        AppProperties.FastApi config = appProperties.getFastApi();
        String endpoint = switch (analysisType) {
            case DME -> config.getDmeEndpoint();
            case DR -> config.getDrEndpoint();
            case DR_UWF -> config.getDrUwfEndpoint();
            case DETAILED_PIPELINE -> config.getDetailedPipelineEndpoint();
        };

        MultiValueMap<String, Object> body = buildMultipartBody(
                imageBytes,
                originalFilename,
                contentType,
                analysisType,
                config.getFileFieldName()
        );

        try {
            log.info("Sending {} inference request to FastAPI endpoint {}", analysisType, endpoint);
            FastApiPredictionResponse response = fastApiRestClient.post()
                    .uri(endpoint)
                    .contentType(MediaType.MULTIPART_FORM_DATA)
                    .accept(MediaType.APPLICATION_JSON)
                    .body(body)
                    .retrieve()
                    .body(FastApiPredictionResponse.class);

            validateMlResponse(response);
            return response;
        } catch (RestClientResponseException ex) {
            if (ex.getStatusCode().is4xxClientError()) {
                String validationMessage = extractClientErrorMessage(ex.getResponseBodyAsString());
                log.warn("FastAPI rejected {} upload ({}): {}",
                        analysisType, ex.getStatusCode().value(), validationMessage);
                throw new InvalidFileException(validationMessage);
            }
            log.error("FastAPI returned HTTP {} from {}: {}",
                    ex.getStatusCode().value(), endpoint, ex.getResponseBodyAsString());
            throw new MlServiceUnavailableException(
                    "ML inference service returned an error (" + ex.getStatusCode().value() + ").",
                    ex
            );
        } catch (ResourceAccessException ex) {
            log.error("Unable to reach FastAPI service at {}{}: {}",
                    config.getBaseUrl(), endpoint, ex.getMessage());
            throw new MlServiceUnavailableException(
                    "ML inference service is unreachable or timed out.",
                    ex
            );
        } catch (RestClientException ex) {
            log.error("Failed to parse FastAPI response from {}: {}", endpoint, ex.getMessage());
            throw new MlServiceUnavailableException(
                    "ML inference service returned an invalid response.",
                    ex
            );
        }
    }

    /**
     * Checks whether the configured FastAPI service responds to its health endpoint.
     */
    public boolean isHealthy() {
        String healthEndpoint = appProperties.getFastApi().getHealthEndpoint();
        try {
            var response = fastApiRestClient.get()
                    .uri(healthEndpoint)
                    .retrieve()
                    .toBodilessEntity();
            return response.getStatusCode().is2xxSuccessful();
        } catch (Exception ex) {
            log.debug("FastAPI health check failed at {}: {}", healthEndpoint, ex.getMessage());
            return false;
        }
    }

    private MultiValueMap<String, Object> buildMultipartBody(
            byte[] imageBytes,
            String originalFilename,
            String contentType,
            AnalysisType analysisType,
            String fileFieldName
    ) {
        String safeName = (originalFilename == null || originalFilename.isBlank())
                ? "retina.jpg"
                : originalFilename;
        MediaType mediaType = parseMediaTypeOrOctetStream(contentType);

        ByteArrayResource fileResource = new ByteArrayResource(imageBytes) {
            @Override
            public String getFilename() {
                return safeName;
            }
        };

        HttpHeaders fileHeaders = new HttpHeaders();
        fileHeaders.setContentType(mediaType);
        fileHeaders.setContentDisposition(
                ContentDisposition.formData()
                        .name(fileFieldName)
                        .filename(safeName)
                        .build()
        );

        MultiValueMap<String, Object> multipart = new LinkedMultiValueMap<>();
        multipart.add(fileFieldName, new HttpEntity<>(fileResource, fileHeaders));
        multipart.add("analysis_type", analysisType.name());
        return multipart;
    }

    private MediaType parseMediaTypeOrOctetStream(String contentType) {
        if (contentType == null || contentType.isBlank()) {
            return MediaType.APPLICATION_OCTET_STREAM;
        }
        try {
            return MediaType.parseMediaType(contentType);
        } catch (IllegalArgumentException ex) {
            return MediaType.APPLICATION_OCTET_STREAM;
        }
    }

    private void validateMlResponse(FastApiPredictionResponse response) {
        if (response == null
                || response.getPredictedClass() == null
                || response.getPredictedLabel() == null
                || response.getPredictedLabel().isBlank()
                || response.getConfidence() == null
                || response.getConfidence().isNaN()
                || response.getConfidence().isInfinite()) {
            throw new MlServiceUnavailableException(
                    "ML inference service returned an incomplete prediction payload."
            );
        }
    }

    private String extractClientErrorMessage(String responseBody) {
        if (responseBody != null && !responseBody.isBlank()) {
            try {
                JsonNode root = objectMapper.readTree(responseBody);
                if (root.hasNonNull("detail") && !root.get("detail").asText().isBlank()) {
                    return root.get("detail").asText();
                }
                if (root.hasNonNull("message") && !root.get("message").asText().isBlank()) {
                    return root.get("message").asText();
                }
            } catch (Exception ignored) {
                // Fall back to generic invalid image message below
            }
        }
        return "Invalid image for the selected analysis type.";
    }
}
