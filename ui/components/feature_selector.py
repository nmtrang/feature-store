"""
Feature selector component for Streamlit UI.
"""
import streamlit as st


def render_feature_selector(feature_store, config, demo_mode=False) -> str:
    """
    Render feature set selector dropdown.

    Args:
        feature_store: FeatureStore instance or demo data dict
        config: Configuration dictionary
        demo_mode: Whether in demo mode

    Returns:
        Selected feature set name
    """
    if demo_mode:
        # In demo mode, use config feature sets
        feature_sets = [fs['name']
                        for fs in config['feature_store']['feature_sets']]
        feature_configs = {
            fs['name']: fs for fs in config['feature_store']['feature_sets']}
    else:
        feature_sets = feature_store.list_feature_sets()
        feature_configs = None

    if not feature_sets:
        st.warning(
            "No feature sets registered. Please configure feature sets in config.yaml")
        return None

    # Create columns for better layout
    col1, col2 = st.columns([2, 1])

    with col1:
        selected = st.selectbox(
            "Select Feature Set",
            options=feature_sets,
            help="Choose a feature set to monitor"
        )

    with col2:
        # Show feature set info
        if selected:
            if demo_mode:
                num_features = len(feature_configs[selected]['features'])
            else:
                feature_set = feature_store.get_feature_set(selected)
                num_features = len(feature_set.features) if feature_set else 0

            st.metric("Number of Features", num_features)

    # Display feature set description
    if selected:
        if demo_mode:
            fs_config = feature_configs[selected]
            with st.expander("📝 Feature Set Details", expanded=False):
                st.markdown(f"**Description:** {fs_config['description']}")
                st.markdown(
                    f"**Features:** {', '.join(fs_config['features'])}")
        else:
            feature_set = feature_store.get_feature_set(selected)
            if feature_set:
                with st.expander("📝 Feature Set Details", expanded=False):
                    st.markdown(f"**Description:** {feature_set.description}")
                    st.markdown(
                        f"**Features:** {', '.join(feature_set.features)}")
                    st.markdown(
                        f"**Last Updated:** {feature_set.updated_at.strftime('%Y-%m-%d %H:%M:%S')}")

    return selected
    st.markdown(
        f"**Last Updated:** {feature_set.updated_at.strftime('%Y-%m-%d %H:%M:%S')}")

    return selected
