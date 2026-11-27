package com.retinascreen.backend.config;

import lombok.Getter;
import lombok.Setter;
import org.springframework.boot.context.properties.ConfigurationProperties;

import java.util.ArrayList;
import java.util.List;

@Getter
@Setter
@ConfigurationProperties(prefix = "app")
public class AppProperties {

    private FastApi fastApi = new FastApi();
    private Upload upload = new Upload();
    private Cors cors = new Cors();

    @Getter
    @Setter
    public static class FastApi {
        private String baseUrl = "http://localhost:8000";
        private String dmeEndpoint = "/predict/dme";
        private String drEndpoint = "/predict/dr";
        private String drUwfEndpoint = "/predict/dr-uwf";
        private String detailedPipelineEndpoint = "/predict/uwf-pipeline";
        private String healthEndpoint = "/health";
        private String fileFieldName = "file";
        private int connectTimeoutMs = 5000;
        private int readTimeoutMs = 30000;
    }

    @Getter
    @Setter
    public static class Upload {
        private boolean saveToDisk = true;
        private String dir = "./uploads";
        private long maxFileSizeBytes = 10L * 1024L * 1024L;
        private List<String> allowedContentTypes = new ArrayList<>(
                List.of("image/jpeg", "image/jpg", "image/png", "image/webp")
        );
    }

    @Getter
    @Setter
    public static class Cors {
        private List<String> allowedOrigins = new ArrayList<>(
                List.of("http://localhost:5173", "http://127.0.0.1:5173")
        );
    }
}
