package com.retinascreen.backend.client;

import com.retinascreen.backend.config.AppProperties;
import com.retinascreen.backend.dto.FastApiPredictionResponse;
import com.retinascreen.backend.exception.MlServiceUnavailableException;
import com.retinascreen.backend.model.AnalysisType;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withServerError;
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
        fastApiClient = new FastApiClient(builder.build(), properties);
    }

    @Test
    void sendsDmePredictionRequestAndParsesSnakeCaseResponse() {
        mockServer.expect(requestTo("http://localhost:8000/predict/dme"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withSuccess(
                        "{\"predicted_class\":1,\"predicted_label\":\"DME\",\"confidence\":0.92}",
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
        mockServer.verify();
    }

    @Test
    void sendsDrPredictionRequestToDrEndpoint() {
        mockServer.expect(requestTo("http://localhost:8000/predict/dr"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withSuccess(
                        "{\"predictedClass\":0,\"predictedLabel\":\"No DR\",\"confidence\":0.89}",
                        MediaType.APPLICATION_JSON
                ));

        FastApiPredictionResponse result = fastApiClient.predict(
                new byte[]{1, 2, 3},
                "retina.png",
                "image/png",
                AnalysisType.DR
        );

        assertThat(result.getPredictedClass()).isEqualTo(0);
        assertThat(result.getPredictedLabel()).isEqualTo("No DR");
        assertThat(result.getConfidence()).isEqualTo(0.89);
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
}
