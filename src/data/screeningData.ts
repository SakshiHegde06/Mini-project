import type {
  AnalysisStepItem,
  DemoOutcome,
  InfoItem,
  OutcomeBannerCopy,
  OutcomeKind,
} from '../types/screening';

export const HERO_LINES: readonly string[] = [
  'Diabetes can quietly damage the eye.',
  'Diabetic retinopathy.',
  'Diabetic macular edema.',
  'Caught early, both can be treated.',
];

export const ABOUT_ITEMS: readonly InfoItem[] = [
  {
    title: 'Diabetic retinopathy (DR)',
    description:
      'Retinal vessels leak, close or grow abnormally. Referable DR is the stage where a specialist should take over.',
  },
  {
    title: 'Diabetic macular edema (DME)',
    description:
      'Fluid collects in the macula, the centre of the retina used for reading and recognising faces. It is a leading cause of vision loss in people with diabetes.',
  },
  {
    title: 'The gap in screening',
    description:
      'Existing tools can call a healthy eye “DME” when the camera or lab lighting changes the image colour and contrast.',
  },
];

export const HOW_IT_WORKS_STEPS: readonly InfoItem[] = [
  {
    title: 'Check the image',
    description:
      'Colour is normalised and borders are cropped. A quality model rejects blurry or dark images so they are retaken, not misread.',
  },
  {
    title: 'Grade referable DR',
    description:
      'A ResNet and EfficientNet pair decides whether the eye needs a specialist, trained to ignore colour shifts between labs.',
  },
  {
    title: 'Look for DME',
    description:
      'The DME model starts from the DR model’s learned weights and uses test-time augmentation to keep predictions stable.',
  },
];

export const ANALYSIS_STEPS: readonly AnalysisStepItem[] = [
  { title: 'Clean the image', subtitle: 'Crop, normalise colour' },
  { title: 'Check image quality', subtitle: 'Good or bad' },
  { title: 'Look for referable DR', subtitle: 'RDR or non-RDR' },
  { title: 'Look for macular edema', subtitle: 'DME or no DME' },
];

export const DEMO_RESULTS: Record<OutcomeKind, DemoOutcome> = {
  refer: {
    q: ['Good quality', 0.94],
    dr: ['Referable DR', 0.88],
    dme: ['DME present', 0.81],
  },
  clear: {
    q: ['Good quality', 0.96],
    dr: ['Non-referable', 0.91],
    dme: ['No DME', 0.93],
  },
  retake: {
    q: ['Bad quality', 0.87],
    dr: null,
    dme: null,
  },
};

export const OUTCOME_COPY: Record<OutcomeKind, OutcomeBannerCopy> = {
  refer: {
    title: 'Refer to a specialist',
    description:
      'Referable diabetic retinopathy and macular edema were found. Book an ophthalmology review.',
  },
  clear: {
    title: 'No referral needed',
    description:
      'The image is good quality and shows no referable DR or DME. Rescreen at the next routine visit.',
  },
  retake: {
    title: 'Retake the image',
    description:
      'The image is too poor for a reliable reading. Check focus, lighting and eyelid coverage, then upload a new image.',
  },
};

export const OUTCOME_OPTIONS: readonly { value: OutcomeKind; label: string }[] = [
  { value: 'refer', label: 'Refer' },
  { value: 'clear', label: 'No referral' },
  { value: 'retake', label: 'Retake' },
];

