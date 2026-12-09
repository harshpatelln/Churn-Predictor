from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app.py", default_timeout=60)
at.run()
print("=== DEFAULT RUN EXCEPTIONS ===")
for e in at.exception:
    print("EXC:", e.value)
print("n_exceptions:", len(at.exception))

print("=== NAVIGATE PAGES ===")
for label in ["Overview", "Segments", "Predict one customer", "Feature importance",
              "High-risk customers", "Model performance", "Train on your own data",
              "Business Case Simulation"]:
    at2 = AppTest.from_file("app.py", default_timeout=60)
    at2.run()
    radios = at2.sidebar.radio
    if radios:
        radios[0].set_value(label).run()
        print(f"--- page: {label} ---")
        for e in at2.exception:
            print("EXC:", e.value)
        print("n_exceptions:", len(at2.exception))
    else:
        print("NO RADIO FOUND")
