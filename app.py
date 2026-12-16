feature = st.selectbox("Choose an image feature", features)
 chart(px.histogram(display, x=feature, color="Group", color_discrete_map=COLORS,
 barmode="overlay", opacity=0.65, nbins=40, title="Feature distributions by group"))
 chart(px.box(display, x="Group", y=feature, color="Group", color_discrete_map=COLORS,
 points=False, title="Group comparison"))
 st.subheader("Example spectrograms")
 for col, folder, label in zip(st.columns(2), ["non_alcoholic", "alcoholic"], LABELS.values()):
 with col:
 st.markdown(f"**{label}**")
 directory = DATA / folder
 examples = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if directory.exists() else []
 if examples:
 selected = st.selectbox("Example image", examples[:50], format_func=lambda p: p.name, key=folder)
 st.image(str(selected), use_container_width=True)
 else:
 st.caption("No source images available in this repository folder.")
 with st.expander("Explore numerical data"):
 st.dataframe(display.head(100), use_container_width=True)
 st.dataframe(df[features].describe().T, use_container_width=True)

elif page == "Machine Learning Analysis":
 hero("Machine Learning Analysis", "Explore the recorded five-fold cross-validation results.")
 metrics()
 results = read_csv("model_comparison.csv")
 if results is not None:
 metric = st.selectbox("Performance metric", ["Accuracy", "Precision", "Recall", "F1"])
 plotted = results.sort_values(metric).copy()
 plotted["Score (%)"] = plotted[metric] * 100
 if metric == "Accuracy":
 plotted["SD (%)"] = plotted["Accuracy_SD"] * 100
 chart(px.bar(plotted, x="Score (%)", y="Model", orientation="h", range_x=[0, 105],
 error_x="SD (%)" if metric == "Accuracy" else None,
 color="Score (%)", color_continuous_scale="Teal", title=f"{metric} by classifier"))
 st.dataframe(results.round(4), use_container_width=True, hide_index=True)
 else:
 st.warning("Train/model_comparison.csv is missing.")
 st.caption("Accuracy SD describes variation across the five folds; it is not a confidence interval.")
 a, b = st.columns(2)
 with a:
 st.subheader("Confusion matrix")
 if (DATA / "confusion_matrix.png").is_file():
 st.image(str(DATA / "confusion_matrix.png"), use_container_width=True)
 else:
 cm = np.array([[2582, 293], [428, 2447]])
 chart(px.imshow(cm, x=list(LABELS.values()), y=list(LABELS.values()),
 text_auto=True, color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual", "color": "Images"}))
 st.caption("Previously reported out-of-fold counts; source figure unavailable.")
 with b:
 st.subheader("ROC curve")
 if (DATA / "roc_curve.png").is_file():
 st.image(str(DATA / "roc_curve.png"), use_container_width=True)
 else:
 st.metric("Reported ROC-AUC", "0.9441")
 st.caption("Original ROC figure unavailable; no curve has been simulated.")
 st.warning("The original evaluation uses stratified image-level folds. Participant-level independence has not been established, so scores may overestimate generalisation.")

elif page == "EEG Classifier":
 hero("Interactive EEG Classifier", "Demonstrate the Random Forest on compatible research spectrogram images.")
 st.warning("Research demonstration only. Use non-identifiable dataset images with the same format as the training images. Do not upload patient data or use predictions for health decisions.")
 df = training_data()
 uploaded = st.file_uploader("Upload a research spectrogram", type=["png", "jpg", "jpeg"])
 if uploaded is not None:
 raw = uploaded.getvalue()
 try:
 with Image.open(BytesIO(raw)) as im:
 if min(im.size) < 2 or im.width * im.height > 10_000_000:
 raise ValueError("Unsupported image dimensions.")
 preview = im.convert("RGB")
 st.image(preview, caption="Uploaded spectrogram", width=420)
 extracted = extract_features(BytesIO(raw))
 names = df.drop(columns="status").columns.tolist()
 if not set(names).issubset(extracted):
 raise ValueError("Extracted features do not match training columns.")
 X = pd.DataFrame([extracted])[names]
 if not np.isfinite(X.to_numpy(dtype=float)).all():
 raise ValueError("Invalid numerical features.")
 except Exception as error:
 st.error(f"Could not process the image: {error}")
 st.stop()
 with st.expander("View the 27 model input features"):
 st.dataframe(X.T.rename(columns={0: "Value"}), use_container_width=True)
 confirmed = st.checkbox("This is a compatible, non-identifiable research spectrogram.")
 if st.button("Run research classification", disabled=not confirmed, type="primary"):
 try:
 with st.spinner("Preparing Random Forest and generating prediction…"):
 model = fit_model(df)
 prediction = int(model.predict(X)[0])
 scores = model.predict_proba(X)[0]
 st.subheader(f"Predicted dataset group: {LABELS[prediction]}")
 probabilities = pd.DataFrame({"Group": [LABELS[int(k)] for k in model.classes_], "Model score (%)": scores * 100})
 chart(px.bar(probabilities, x="Group", y="Model score (%)", color="Group", color_discrete_map=COLORS, range_y=[0, 100]))
 st.caption("Scores are uncalibrated model outputs, not clinical probabilities. The demonstration model is fitted on the full CSV; training images are not an independent test.")
 except Exception as error:
 st.error(f"Model could not run: {error}")
 else:
 st.info("Upload a compatible PNG or JPEG spectrogram to begin.")

else:
 hero("Research Findings", "Interpret the results responsibly and identify the next research steps.")
 st.subheader("Key findings")
 st.write("Random Forest achieved the highest mean cross-validation accuracy among the seven evaluated classifiers (87.46%, SD 1.26 percentage points). SVM (RBF) followed closely at 87.11%. The results suggest that image features distinguish the dataset labels within this evaluation design.")
 st.subheader("Limitations")
 st.markdown("- Multiple images from the same participant may occur in different folds.\n- Image formatting, colour maps or acquisition artefacts may influence predictions.\n- Image intensity statistics are not direct measurements of EEG band power.\n- External validation and clinical utility have not been established.\n- The model cannot determine current alcohol consumption or diagnose alcohol dependence.")
 st.subheader("Future research")
 st.markdown("- Recover participant IDs and use participant-grouped cross-validation.\n- Evaluate on a genuinely independent dataset.\n- Compare image features with raw EEG spectral features.\n- Investigate calibration, confounding and model robustness.")
 st.markdown("[Project repository and methodology](https://github.com/caglahuner/alcohol)")

st.divider()
st.caption("NeuroTech DevLab · EEG Alcohol Classification · Educational research only")
