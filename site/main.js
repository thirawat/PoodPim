// PoodPim site: pick the visitor's computer, show the latest version, copy buttons, sticky download bar.
(function () {
  "use strict";
  var LINKS = {
    mac: "https://github.com/thirawat/PoodPim/releases/latest/download/PoodPim-mac.pkg",
    windows: "https://github.com/thirawat/PoodPim/releases/latest/download/PoodPim-windows-setup.exe"
  };

  function detectOS() {
    var ua = navigator.userAgent || "";
    var touchMac = /Macintosh/.test(ua) && navigator.maxTouchPoints > 1; // iPad asking for the desktop site
    if (/iPhone|iPad|iPod|Android/.test(ua) || touchMac) return "phone";
    if (/Windows/.test(ua)) return "windows";
    if (/Macintosh|Mac OS X/.test(ua)) return "mac";
    return "other";
  }

  var os = detectOS();
  var downloads = document.querySelector("[data-downloads]");

  if (os === "mac" || os === "windows") {
    var other = os === "mac" ? "windows" : "mac";
    var mine = downloads.querySelector('[data-os="' + os + '"]');
    var theirs = downloads.querySelector('[data-os="' + other + '"]');
    downloads.insertBefore(mine, downloads.firstChild);
    theirs.classList.add("is-second");
    var panel = document.querySelector('[data-os-panel="' + os + '"]');
    if (panel) {
      panel.classList.add("is-yours");
      panel.parentNode.insertBefore(panel, panel.parentNode.firstChild);
    }
  } else if (os === "phone") {
    document.querySelector("[data-phone]").hidden = false;
    downloads.querySelectorAll(".btn").forEach(function (b) { b.classList.add("is-second"); });
  }

  // The demo autoplays; a visitor who asked for less motion gets it paused (the controls still work).
  var demo = document.querySelector("[data-demo]");
  if (demo && window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches) {
    demo.removeAttribute("autoplay");
    demo.pause();
  }

  // The latest version number, from GitHub. The page reads fine without it.
  var versionEl = document.querySelector("[data-version]");
  if (versionEl && window.fetch) {
    fetch("https://api.github.com/repos/thirawat/PoodPim/releases/latest", { headers: { Accept: "application/vnd.github+json" } })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (j) {
        var tag = j && typeof j.tag_name === "string" ? j.tag_name.replace(/^v/, "") : "";
        if (/^[0-9][0-9A-Za-z.\-]*$/.test(tag)) versionEl.textContent = "เวอร์ชัน " + tag;
      })
      .catch(function () {});
  }

  // Copy buttons: the label itself says whether it worked.
  document.querySelectorAll("[data-copy]").forEach(function (btn) {
    var label = btn.textContent;
    var timer = 0;
    btn.addEventListener("click", function () {
      var text = btn.parentNode.querySelector("code").textContent;
      var status = btn.parentNode.querySelector("[data-copy-status]");
      var done = function (state, word) {
        btn.dataset.state = state;
        btn.textContent = word;
        if (status) status.textContent = word;
        clearTimeout(timer);
        timer = setTimeout(function () {
          btn.textContent = label;
          delete btn.dataset.state;
          if (status) status.textContent = "";
        }, 2000);
      };
      if (!navigator.clipboard) { done("error", "คัดลอกไม่ได้"); return; }
      navigator.clipboard.writeText(text).then(
        function () { done("success", "คัดลอกแล้ว"); },
        function () { done("error", "คัดลอกไม่ได้"); }
      );
    });
  });

  // Sticky bar: shown once the hero buttons have scrolled away, hidden again at the install section.
  var bar = document.querySelector("[data-sticky]");
  var install = document.getElementById("install");
  if (bar && install && "IntersectionObserver" in window && os !== "phone") {
    var link = bar.querySelector("[data-sticky-link]");
    if (LINKS[os]) {
      link.href = LINKS[os];
      link.textContent = os === "mac" ? "ดาวน์โหลดสำหรับ Mac" : "ดาวน์โหลดสำหรับ Windows";
    }
    bar.hidden = false;
    var pastHero = false;
    var atInstall = false;
    var update = function () { bar.classList.toggle("is-shown", pastHero && !atInstall); };
    new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { pastHero = !e.isIntersecting && e.boundingClientRect.top < 0; });
      update();
    }).observe(downloads);
    new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { atInstall = e.isIntersecting || e.boundingClientRect.top < 0; });
      update();
    }).observe(install);
  }
})();
