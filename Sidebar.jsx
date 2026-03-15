/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */
import c from "clsx";
import useStore from "./store";
import { setSidebarOpen, setTargetImage } from "./actions";

const formatDate = (isoDate) => {
  if (!isoDate) return null;
  try {
    const d = new Date(isoDate);
    return d.toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" });
  } catch { return isoDate; }
};

const Sidebar = () => {
  const images = useStore.use.images();
  const isSidebarOpen = useStore.use.isSidebarOpen();

  return (
    <aside className={c("sidebar", { open: isSidebarOpen })}>
      <button
        className="closeButton"
        onClick={() => setSidebarOpen(false)}
        aria-label="Close sidebar"
      >
        <span className="icon">close</span>
      </button>

      <ul>
        {images?.map((image) => {
          const meta = image.metadata || {};
          return (
            <li key={image.id} onClick={() => setTargetImage(image.id)}>
              <img
                src={image.url}
                alt={meta.filename || "Photo"}
                className="thumbnail"
              />
              <div className="sidebar-item-info">
                <p className="sidebar-desc">{image.description || "Photo"}</p>
                <div className="sidebar-meta">
                  {meta.date && <span><span className="icon meta-icon">calendar_today</span>{formatDate(meta.date)}</span>}
                  {meta.camera && <span><span className="icon meta-icon">photo_camera</span>{meta.camera}</span>}
                  {meta.location && <span><span className="icon meta-icon">location_on</span>{meta.location}</span>}
                  {meta.gps && !meta.location && <span><span className="icon meta-icon">location_on</span>{meta.gps[0].toFixed(2)}, {meta.gps[1].toFixed(2)}</span>}
                </div>
              </div>
            </li>
          );
        })}
        {(!images || images.length === 0) && <li>No images available.</li>}
      </ul>
    </aside>
  );
};

export default Sidebar;
