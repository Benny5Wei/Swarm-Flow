// New captures offer three native sizes. Historical task metadata stays readable.
export const DEFAULT_CAPTURE_RESOLUTION='1280×720';
export const CAPTURE_QUALITY_REVISION=2;
export const CAPTURE_RESOLUTIONS=['640×360','1280×720','1920×1080'];
const READABLE_CAPTURE_RESOLUTIONS=[...CAPTURE_RESOLUTIONS,'2560×1440','3840×2160'];
function isSelectableQuality(quality) {
  return Object.values(quality).every(value=>CAPTURE_RESOLUTIONS.includes(value));
}
export function qualityFromCapture(capture={}) {
  if(!capture||typeof capture!=='object'||Array.isArray(capture))throw new Error('采集画质配置无效');
  const overview=capture.third_person_native_resolution===undefined?DEFAULT_CAPTURE_RESOLUTION:capture.third_person_native_resolution;
  const legacy=['1920×1080','3840×2160'].includes(overview);
  const fpv=capture.fpv_native_resolution===undefined?(legacy?'1920×1080':overview):capture.fpv_native_resolution;
  if(![overview,fpv].every(value=>READABLE_CAPTURE_RESOLUTIONS.includes(value)))throw new Error('请选择支持的采集画质');
  return {fpv_native_resolution:fpv,third_person_native_resolution:overview};
}
export function readCaptureQuality(select) {
  const values=select.value.split('|');
  if(values.length<1||values.length>2||!values.every(value=>CAPTURE_RESOLUTIONS.includes(value)))throw new Error('请选择支持的采集画质');
  return {fpv_native_resolution:values[0],third_person_native_resolution:values[1]||values[0]};
}
export function setCaptureQuality(select,capture) {
  const quality=qualityFromCapture(capture),reset=!isSelectableQuality(quality);
  const fpv=reset?DEFAULT_CAPTURE_RESOLUTION:quality.fpv_native_resolution;
  const overview=reset?DEFAULT_CAPTURE_RESOLUTION:quality.third_person_native_resolution;
  const value=fpv===overview?fpv:`${fpv}|${overview}`;
  if(fpv!==overview&&!Array.from(select.options).some(option=>option.value===value)) {
    const option=document.createElement('option');option.value=value;
    const label=globalThis.ConsolePreferences?.translate('已载入配置')||'已载入配置';
    option.textContent=`${label} · FPV ${fpv} / ${overview}`;
    select.append(option);
  }
  select.value=value;
  return reset;
}
export function restoredDraftRequest(record) {
  // Keep deliberate low-resolution choices from the first quality selector.
  if([1,CAPTURE_QUALITY_REVISION].includes(record.capture_quality_revision)
      &&isSelectableQuality(qualityFromCapture(record.request?.capture)))return record.request;
  // Old browser drafts often contain the previous hard-coded 4K default.
  // Removed high-resolution choices also migrate; never modify the source record.
  return {...record.request,capture:{...record.request?.capture,
    fpv_native_resolution:DEFAULT_CAPTURE_RESOLUTION,third_person_native_resolution:DEFAULT_CAPTURE_RESOLUTION}};
}
