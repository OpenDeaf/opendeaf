import { MultimodalWorkbench } from "./MultimodalWorkbench";

// Re-export every existing `/api/v3/doc` contract type and helper so all callers
// and existing tests remain 100% backwards-compatible.
export {
  ACCEPTED_DOC_EXTENSIONS,
  MAX_DOC_UPLOAD_BYTES,
  fetchDocHealth,
  formatExactRational,
  formatQuantityObligation,
  getActiveNmmCues,
  getStatus6Meta,
  translateDocumentText,
  uploadDocumentFile,
  type DocClausePlanV2,
  type DocCodePointSpan,
  type DocDirectionalArc,
  type DocDomain,
  type DocHealthResponse,
  type DocLocusAssignment,
  type DocStatus6,
  type DocStreamPayload,
  type DocStreamPlanItem,
  type DocTextFormat,
  type DocTranslateRequest,
  type DocTranslateResponse,
  type DocVerificationReport,
  type DocVerificationViolation,
  type HKSLNMMControlsV2,
  type QuantityObligationV2,
} from "./multimodal";

export interface DocumentTranslatorProps {
  sign: string;
  onPlayClause: (clauseText: string, signLanguage: string) => void;
  onClose?: () => void;
}

export function DocumentTranslator({
  sign,
  onPlayClause,
  onClose,
}: DocumentTranslatorProps) {
  return (
    <MultimodalWorkbench
      sign={sign}
      onPlayClause={onPlayClause}
      onClose={onClose}
      embedded
    />
  );
}
