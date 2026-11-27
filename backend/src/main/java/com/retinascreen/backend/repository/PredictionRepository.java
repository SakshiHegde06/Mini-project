package com.retinascreen.backend.repository;

import com.retinascreen.backend.model.AnalysisType;
import com.retinascreen.backend.model.Prediction;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.mongodb.repository.MongoRepository;

public interface PredictionRepository extends MongoRepository<Prediction, String> {

    Page<Prediction> findAllByOrderByPredictionDateDesc(Pageable pageable);

    Page<Prediction> findByAnalysisTypeOrderByPredictionDateDesc(
            AnalysisType analysisType,
            Pageable pageable
    );
}
