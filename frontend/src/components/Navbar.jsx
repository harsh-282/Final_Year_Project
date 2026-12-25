import { useState } from "react";
import { NavLink } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

const NAV_ITEMS = [
  { to: "/", label: "Home", end: true },
  { to: "/heart-disease", label: "Heart Disease" },
  { to: "/diabetes", label: "Diabetes" },
  { to: "/ckd", label: "CKD" },
  { to: "/history", label: "History" },
  { to: "/about", label: "About" },
];

function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);
  const { user, logout, openAuthModal } = useAuth();

  const closeMenu = () => setMenuOpen(false);

  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <div className="navbar-top-row">
          <NavLink to="/" className="brand" onClick={closeMenu}>
            <div className="brand-mark" aria-hidden="true">
              <svg
                width="20"
                height="20"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
              </svg>
            </div>
            <div>
              <div className="brand-title">Clinical Decision Support</div>
              <div className="brand-subtitle">
                Ensemble ML Chronic Disease Framework
              </div>
            </div>
          </NavLink>

          <button
            type="button"
            className="nav-toggle"
            aria-label={menuOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={menuOpen}
            aria-controls="primary-navigation"
            onClick={() => setMenuOpen((prev) => !prev)}
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              {menuOpen ? (
                <>
                  <line x1="18" y1="6" x2="6" y2="18" />
                  <line x1="6" y1="6" x2="18" y2="18" />
                </>
              ) : (
                <>
                  <line x1="4" y1="7" x2="20" y2="7" />
                  <line x1="4" y1="12" x2="20" y2="12" />
                  <line x1="4" y1="17" x2="20" y2="17" />
                </>
              )}
            </svg>
          </button>
        </div>

        <nav
          id="primary-navigation"
          className={`nav-links ${menuOpen ? "is-open" : ""}`}
          aria-label="Main navigation"
        >
          {NAV_ITEMS.map(({ to, label, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={closeMenu}
              className={({ isActive }) =>
                `nav-link ${isActive ? "active" : ""}`
              }
            >
              {label}
            </NavLink>
          ))}

          {user ? (
            <div className="nav-auth-group">
              <span className="user-pill" title={user.email}>
                {user.name}
              </span>
              <button
                type="button"
                className="btn-refresh"
                onClick={() => {
                  logout();
                  closeMenu();
                }}
              >
                Sign Out
              </button>
            </div>
          ) : (
            <button
              type="button"
              className="btn btn-primary nav-signin-btn"
              onClick={() => {
                closeMenu();
                openAuthModal("options");
              }}
            >
              Sign In
            </button>
          )}
        </nav>
      </div>
    </header>
  );
}

export default Navbar;
