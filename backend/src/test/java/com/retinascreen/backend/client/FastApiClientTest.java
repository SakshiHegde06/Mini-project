package com.retinascreen.backend.client;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.retinascreen.backend.config.AppProperties;
import com.retinascreen.backend.dto.FastApiPredictionResponse;
import com.retinascreen.backend.exception.InvalidFileException;
import com.retinascreen.backend.exception.MlServiceUnavailableException;
import com.retinascreen.backend.model.AnalysisType;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withServerError;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withStatus;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

class FastApiClientTest {

    private MockRestServiceServer mockServer;
    private FastApiClient fastApiClient;

    @BeforeEach
    void setUp() {
        AppProperties properties = new AppProperties();
        properties.getFastApi().setBaseUrl("http://localhost:8000");

        RestClient.Builder builder = RestClient.builder().baseUrl("http://localhost:8000");
        mockServer = MockRestServiceServer.bindTo(builder).build();
        fastApiClient = new FastApiClient(builder.build(), properties, new ObjectMapper());
    }

    @Test
    void sendsDmePredictionRequestAndParsesSnakeCaseResponse() {
        mockServer.expect(requestTo("http://localhost:8000/predict/dme"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withSuccess(
                        "{\"predicted_class\":1,\"predicted_label\":\"DME\",\"confidence\":0.92,\"gradcam_layer\":\"features[-1]\",\"gradcam_target_class\":1,\"gradcam_image\":\"data:image/png;base64,abc\"}",
                        MediaType.APPLICATION_JSON
                ));

        FastApiPredictionResponse result = fastApiClient.predict(
                new byte[]{1, 2, 3},
                "retina.jpg",
                "image/jpeg",
                AnalysisType.DME
        );

        assertThat(result.getPredictedClass()).isEqualTo(1);
        assertThat(result.getPredictedLabel()).isEqualTo("DME");
        assertThat(result.getConfidence()).isEqualTo(0.92);
        assertThat(result.getGradcamLayer()).isEqualTo("features[-1]");
        assertThat(result.getGradcamTargetClass()).isEqualTo(1);
        assertThat(result.getGradcamImage()).isEqualTo("data:image/png;base64,abc");
        mockServer.verify();
    }

    @Test
    void sendsDrPredictionRequestToDrEndpoint() {
        mockServer.expect(requestTo("http://localhost:8000/predict/dr"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withSuccess(
                        "{\"predicted_class\":2,\"predicted_label\":\"2\",\"confidence\":0.87,\"class_probabilities\":{\"0\":0.02,\"1\":0.04,\"2\":0.87,\"3\":0.03,\"4\":0.04}}",
                        MediaType.APPLICATION_JSON
                ));

        FastApiPredictionResponse result = fastApiClient.predict(
                new byte[]{1, 2, 3},
                "retina.png",
                "image/png",
                AnalysisType.DR
        );

        assertThat(result.getPredictedClass()).isEqualTo(2);
        assertThat(result.getPredictedLabel()).isEqualTo("2");
        assertThat(result.getConfidence()).isEqualTo(0.87);
        assertThat(result.getClassProbabilities()).containsEntry("2", 0.87);
        mockServer.verify();
    }

    @Test
    void sendsDrUwfPredictionRequestToUwfEndpoint() {
        mockServer.expect(requestTo("http://localhost:8000/predict/dr-uwf"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withSuccess(
                        "{\"predicted_class\":2,\"predicted_label\":\"Moderate NPDR\",\"confidence\":0.78}",
                        MediaType.APPLICATION_JSON
                ));

        FastApiPredictionResponse result = fastApiClient.predict(
                new byte[]{1, 2, 3},
                "uwf.jpg",
                "image/jpeg",
                AnalysisType.DR_UWF
        );

        assertThat(result.getPredictedClass()).isEqualTo(2);
        assertThat(result.getPredictedLabel()).isEqualTo("Moderate NPDR");
        assertThat(result.getConfidence()).isEqualTo(0.78);
        mockServer.verify();
    }

    @Test
    void sendsDetailedPipelineRequestAndParsesTaskFields() {
        mockServer.expect(requestTo("http://localhost:8000/predict/uwf-pipeline"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withSuccess(
                        "{\"predicted_class\":1,\"predicted_label\":\"Refer to specialist (DR Positive - Class 2 (Moderate NPDR))\",\"confidence\":0.84,\"decision\":\"Refer to specialist\",\"quality_good_prob\":0.91,\"quality_is_good\":true,\"rdr_prob\":0.84,\"rdr_positive\":true,\"dr_positive\":true,\"dr_class\":2,\"dr_class_label\":\"Moderate NPDR\",\"dr_severity\":\"Moderate (Referable)\",\"dr_staging_source\":\"DR_UWF\",\"dme_prob\":0.21,\"dme_positive\":false}",
                        MediaType.APPLICATION_JSON
                ));

        FastApiPredictionResponse result = fastApiClient.predict(
                new byte[]{1, 2, 3},
                "uwf.jpg",
                "image/jpeg",
                AnalysisType.DETAILED_PIPELINE
        );

        assertThat(result.getDecision()).isEqualTo("Refer to specialist");
        assertThat(result.getQualityIsGood()).isTrue();
        assertThat(result.getRdrPositive()).isTrue();
        assertThat(result.getDrPositive()).isTrue();
        assertThat(result.getDrClass()).isEqualTo(2);
        assertThat(result.getDrClassLabel()).isEqualTo("Moderate NPDR");
        assertThat(result.getDrSeverity()).isEqualTo("Moderate (Referable)");
        assertThat(result.getDrStagingSource()).isEqualTo("DR_UWF");
        assertThat(result.getDmePositive()).isFalse();
        mockServer.verify();
    }

    @Test
    void throwsMlServiceUnavailableWhenFastApiReturns500() {
        mockServer.expect(requestTo("http://localhost:8000/predict/dme"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withServerError());

        assertThatThrownBy(() -> fastApiClient.predict(
                new byte[]{1, 2, 3},
                "retina.jpg",
                "image/jpeg",
                AnalysisType.DME
        ))
                .isInstanceOf(MlServiceUnavailableException.class)
                .hasMessageContaining("500");
        mockServer.verify();
    }

    @Test
    void throwsMlServiceUnavailableWhenPayloadIsIncomplete() {
        mockServer.expect(requestTo("http://localhost:8000/predict/dme"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withSuccess("{\"predicted_class\":1}", MediaType.APPLICATION_JSON));

        assertThatThrownBy(() -> fastApiClient.predict(
                new byte[]{1, 2, 3},
                "retina.jpg",
                "image/jpeg",
                AnalysisType.DME
        ))
                .isInstanceOf(MlServiceUnavailableException.class)
                .hasMessageContaining("incomplete");
        mockServer.verify();
    }

    @Test
    void propagatesFastApi400ValidationMessageAsInvalidFileException() {
        mockServer.expect(requestTo("http://localhost:8000/predict/dr"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withStatus(HttpStatus.BAD_REQUEST)
                        .contentType(MediaType.APPLICATION_JSON)
                        .body("{\"success\":false,\"detail\":\"Invalid image: Please upload a retinal fundus image for DR analysis.\",\"error_code\":\"INVALID_IMAGE\"}"));

        assertThatThrownBy(() -> fastApiClient.predict(
                new byte[]{1, 2, 3},
                "barbie.jpg",
                "image/jpeg",
                AnalysisType.DR
        ))
                .isInstanceOf(InvalidFileException.class)
                .hasMessage("Invalid image: Please upload a retinal fundus image for DR analysis.");
        mockServer.verify();
    }
}
