/** The less reliable topics' marker: a visible asterisk, and words for screen readers. */
export function WeakMark() {
  return (
    <>
      <span aria-hidden="true">*</span>
      <span className="visually-hidden"> (found less reliably)</span>
    </>
  );
}
