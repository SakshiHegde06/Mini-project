package com.retinascreen.backend.config;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.web.client.RestClient;

@Configuration
public class RestClientConfig {

    @Bean
    public RestClient fastApiRestClient(AppProperties appProperties) {
        AppProperties.FastApi fastApi = appProperties.getFastApi();

        SimpleClientHttpRequestFactory requestFactory = new SimpleClientHttpRequestFactory();
        requestFactory.setConnectTimeout(fastApi.getConnectTimeoutMs());
        requestFactory.setReadTimeout(fastApi.getReadTimeoutMs());

        return RestClient.builder()
                .baseUrl(fastApi.getBaseUrl())
                .requestFactory(requestFactory)
                .build();
    }
}
