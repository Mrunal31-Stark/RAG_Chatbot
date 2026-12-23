import { useState } from "react";


function UploadPanel({ currentUser, role, isLoading, onUpload }) {
  const [files, setFiles] = useState([]);
  const [audience, setAudience] = useState("private");
  const [results, setResults] = useState([]);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");

  const handleSubmit = async (event) => {
    event.preventDefault();
    const form = event.currentTarget;

    if (files.length === 0) {
      setError("Choose at least one PDF or text file first.");
      return;
    }

    setError("");
    setResults([]);
    setStatus(`Uploading and indexing ${files.length} file(s)...`);

    try {
      const payload = await onUpload(files, role === "hr" ? audience : "private");
      setStatus(payload.message || "Upload finished.");
      setResults(payload.files || []);
      setFiles([]);
      form.reset();
    } catch (requestError) {
      setStatus("");
      setError(requestError instanceof Error ? requestError.message : "Upload failed.");
    }
  };

  return (
    <section className="side-card upload-panel">
      <div className="side-card-header">
        <h2>Document Upload</h2>
        <p>
          Upload one or more PDF or text files.{" "}
          {role === "hr" ? "Choose who can get answers from them." : "Only you can see them."}
        </p>
      </div>

      <form className="upload-form" onSubmit={handleSubmit}>
        <input
          type="file"
          multiple
          aria-label="Documents to upload"
          accept=".pdf,.txt,.md,text/plain,application/pdf"
          onChange={(event) => setFiles(Array.from(event.target.files || []))}
          disabled={!currentUser || isLoading}
        />
        {role === "hr" && (
          <label className="audience-field">
            Visible to
            <select
              value={audience}
              onChange={(event) => setAudience(event.target.value)}
              disabled={isLoading}
            >
              <option value="private">Only me</option>
              <option value="hr">HR only</option>
              <option value="everyone">All employees</option>
            </select>
          </label>
        )}
        <button
          type="submit"
          className="primary-button"
          disabled={!currentUser || isLoading || files.length === 0}
        >
          {isLoading ? "Working..." : "Upload Documents"}
        </button>
      </form>

      {!currentUser && (
        <p className="helper-text">Login or register to upload documents.</p>
      )}
      {status && <p className="upload-status success">{status}</p>}
      {results.length > 0 && (
        <ul className="upload-results">
          {results.map((result, index) => (
            <li key={index} className={result.error ? "error" : ""}>
              {result.fileName}: {result.error || `${result.chunksAdded} chunks indexed`}
            </li>
          ))}
        </ul>
      )}
      {error && <p className="upload-status error">{error}</p>}
    </section>
  );
}


export default UploadPanel;
